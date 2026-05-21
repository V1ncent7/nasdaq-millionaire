#!/usr/bin/env python
"""Background Universe Scanner — batch quant + ML scoring across S&P 500.

Two-stage pipeline:
  Stage 1 (pre-screen):  Bulk OHLCV download → momentum + trend filter
  Stage 2 (full score):  TechnicalDataFetcher → compute_quant_scores → LGBMPredictor

Zero LLM cost — deterministic quant and local LightGBM model only.

Usage:
    python scripts/universe_scan.py                       # default: sp500, top 30
    python scripts/universe_scan.py --top-n 50            # more results
    python scripts/universe_scan.py --max-workers 12      # more parallelism
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Imports from framework ───────────────────────────────────────────────────
from src.data.technical import TechnicalDataFetcher
from src.data.quant_score import compute_quant_scores
from src.data.models import PriceData, FundamentalData
from src.ml.predictor import LGBMPredictor

CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_FILE = CACHE_DIR / "universe_scores.json"


# ── Stage 1: Momentum Pre-Screen ────────────────────────────────────────────

def momentum_prescreen(
    symbols: list[str],
    min_return_1m: float = -0.10,
) -> tuple[list[str], pd.DataFrame]:
    """Fast bulk filter: reject stocks with 1-month return < min_return_1m
    AND below 50-SMA.  Returns survivors + their 3-month OHLCV data.
    """
    import yfinance as yf

    logger.info("Stage 1: Pre-screening %d symbols...", len(symbols))
    t0 = time.time()

    try:
        raw = yf.download(symbols, period="3mo", threads=True)
    except Exception as exc:
        logger.warning("Bulk download failed: %s — returning all symbols", exc)
        return symbols, pd.DataFrame()

    if raw.empty:
        logger.warning("Empty download — returning all symbols")
        return symbols, pd.DataFrame()

    # Handle multi-level columns
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"]
    else:
        closes = raw[["Close"]]
        closes.columns = symbols[:closes.shape[1]]

    survivors: list[str] = []
    for sym in closes.columns:
        col = closes[sym].dropna()
        if len(col) < 22:
            continue

        price_now = float(col.iloc[-1])
        price_1m_ago = float(col.iloc[-min(21, len(col) - 1)])
        ret_1m = (price_now - price_1m_ago) / price_1m_ago if price_1m_ago > 0 else 0

        sma_50 = float(col.tail(50).mean()) if len(col) >= 50 else float(col.mean())

        # Reject only if BOTH conditions fail (lenient filter)
        if ret_1m < min_return_1m and price_now < sma_50:
            continue
        survivors.append(str(sym))

    elapsed = time.time() - t0
    logger.info(
        "Pre-screen: %d → %d survivors (%.1fs)",
        len(symbols), len(survivors), elapsed,
    )
    return survivors, raw


# ── Stage 2: Full Quant + ML Scoring ────────────────────────────────────────

def _score_single_symbol(
    symbol: str,
    tech_fetcher: TechnicalDataFetcher,
    predictor: LGBMPredictor,
) -> dict | None:
    """Score a single symbol.  Returns dict or None on failure."""
    import yfinance as yf

    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="2y")
        if hist.empty or len(hist) < 120:
            return None

        current_price = float(hist["Close"].iloc[-1])
        prev_close = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else current_price
        change_pct = (current_price - prev_close) / prev_close * 100 if prev_close else 0

        # Build PriceData
        price_data = PriceData(
            symbol=symbol,
            current_price=current_price,
            previous_close=prev_close,
            change_pct=change_pct,
            high_52w=float(hist["High"].tail(252).max()),
            low_52w=float(hist["Low"].tail(252).min()),
            volume=int(hist["Volume"].iloc[-1]),
            avg_volume=int(hist["Volume"].tail(20).mean()),
            history_csv="",
        )

        # Technical indicators
        tech = tech_fetcher.compute_indicators(symbol, hist)

        # Fundamental data (best-effort from yfinance)
        info: dict = {}
        try:
            info = ticker.info or {}
        except Exception:
            pass

        fund = FundamentalData(
            symbol=symbol,
            market_cap=info.get("marketCap"),
            trailing_pe=info.get("trailingPE"),
            forward_pe=info.get("forwardPE"),
            price_to_book=info.get("priceToBook"),
            dividend_yield=info.get("dividendYield"),
            beta=info.get("beta"),
            trailing_eps=info.get("trailingEps"),
            forward_eps=info.get("forwardEps"),
            revenue_growth=info.get("revenueGrowth"),
            earnings_growth=info.get("earningsGrowth"),
            profit_margins=info.get("profitMargins"),
            return_on_equity=info.get("returnOnEquity"),
            debt_to_equity=info.get("debtToEquity"),
            free_cashflow=info.get("freeCashflow"),
            sector=info.get("sector"),
            industry=info.get("industry"),
            analyst_target_mean=info.get("targetMeanPrice"),
            analyst_recommendation=info.get("recommendationKey"),
        )

        # Quant scoring
        scores = compute_quant_scores(price_data, tech, fund)
        quant_base = scores.overall_score

        # ML scoring
        ml_result = predictor.predict(symbol, hist)
        ml_score = ml_result.ml_score if ml_result.model_available else float("nan")

        # Blend
        if ml_result.model_available and not math.isnan(ml_score):
            final_score = 0.70 * quant_base + 0.30 * ml_score
        else:
            final_score = quant_base

        # Signal
        if final_score >= 68:
            signal = "STRONG_BUY"
        elif final_score >= 55:
            signal = "BUY"
        elif final_score >= 45:
            signal = "HOLD"
        elif final_score >= 35:
            signal = "SELL"
        else:
            signal = "STRONG_SELL"

        return {
            "symbol": symbol,
            "quant_score": round(quant_base, 1),
            "ml_score": round(ml_score, 1) if not math.isnan(ml_score) else None,
            "final_score": round(final_score, 1),
            "signal": signal,
            "tech_score": round(scores.technical_composite, 1),
            "fund_score": round(scores.fundamental_composite, 1),
            "trend_gate": scores.trend_gate_passes,
            "price": round(current_price, 2),
            "change_pct": round(change_pct, 2),
            "sector": info.get("sector", "Unknown"),
            "market_cap_b": round(info.get("marketCap", 0) / 1e9, 1) if info.get("marketCap") else None,
        }

    except Exception as exc:
        logger.debug("Failed to score %s: %s", symbol, exc)
        return None


def full_quant_score(
    symbols: list[str],
    max_workers: int = 8,
) -> list[dict]:
    """Stage 2: Full scoring on surviving symbols using thread pool."""
    logger.info("Stage 2: Scoring %d symbols (workers=%d)...", len(symbols), max_workers)
    t0 = time.time()

    tech_fetcher = TechnicalDataFetcher()
    predictor = LGBMPredictor()

    results: list[dict] = []
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_score_single_symbol, sym, tech_fetcher, predictor): sym
            for sym in symbols
        }

        for future in as_completed(futures):
            sym = futures[future]
            completed += 1
            try:
                result = future.result()
                if result is not None:
                    results.append(result)
            except Exception as exc:
                logger.debug("Error scoring %s: %s", sym, exc)

            if completed % 25 == 0:
                logger.info("  Progress: %d/%d scored", completed, len(symbols))

    elapsed = time.time() - t0
    logger.info(
        "Full scoring: %d/%d successful (%.1fs, %.1fs/sym avg)",
        len(results), len(symbols), elapsed,
        elapsed / max(len(symbols), 1),
    )

    # Sort by final_score descending
    results.sort(key=lambda r: r.get("final_score", 0), reverse=True)
    return results


# ── Cache ────────────────────────────────────────────────────────────────────

def save_results(
    results: list[dict],
    top_n: int,
    universe: str,
    total_scanned: int,
    prescreen_survivors: int,
) -> Path:
    """Save top-N results to JSON cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "universe": universe,
        "total_scanned": total_scanned,
        "prescreen_survivors": prescreen_survivors,
        "scored_successfully": len(results),
        "top_n": top_n,
        "results": results[:top_n],
    }

    CACHE_FILE.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("Saved top %d results to %s", top_n, CACHE_FILE)
    return CACHE_FILE


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Background Universe Scanner — quant + ML scoring across S&P 500",
    )
    parser.add_argument("--top-n", type=int, default=30, help="Number of top results to cache")
    parser.add_argument("--universe", default="sp500", choices=["sp500", "custom"],
                        help="Universe source")
    parser.add_argument("--max-workers", type=int, default=8, help="Thread pool size")
    parser.add_argument("--skip-prescreen", action="store_true",
                        help="Skip momentum filter (score all symbols)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )

    # Get universe
    from src.data.scanner import MarketScanner
    scanner = MarketScanner(config={"universe": args.universe})
    all_symbols = scanner.get_universe()
    logger.info("Universe: %s (%d symbols)", args.universe, len(all_symbols))

    t_start = time.time()

    # Stage 1: Pre-screen
    if args.skip_prescreen:
        survivors = all_symbols
    else:
        survivors, _ = momentum_prescreen(all_symbols)

    # Stage 2: Full scoring
    results = full_quant_score(survivors, max_workers=args.max_workers)

    # Save
    path = save_results(
        results=results,
        top_n=args.top_n,
        universe=args.universe,
        total_scanned=len(all_symbols),
        prescreen_survivors=len(survivors),
    )

    elapsed = time.time() - t_start
    logger.info("Total time: %.0fs", elapsed)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Universe Scan Complete — {args.universe.upper()}")
    print(f"{'='*60}")
    print(f"  Scanned:    {len(all_symbols)} symbols")
    print(f"  Pre-screen: {len(survivors)} survivors")
    print(f"  Scored:     {len(results)} successful")
    print(f"  Time:       {elapsed:.0f}s")
    print(f"  Cached:     {path}")
    print(f"\nTop 10:")
    for r in results[:10]:
        print(
            f"  {r['symbol']:6s}  score={r['final_score']:5.1f}  "
            f"signal={r['signal']:12s}  sector={r.get('sector', 'N/A')}"
        )


if __name__ == "__main__":
    main()
