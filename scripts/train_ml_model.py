#!/usr/bin/env python3
"""Train LightGBM binary classifier on Alpha158-inspired features.

Downloads 5 years of daily OHLCV data for a universe of stocks, computes
Alpha158 features for each bar, labels each bar as 1 (positive 20-day
forward return) or 0 (negative), trains a LightGBM model via time-series
cross-validation, and saves it to models/lgbm_alpha158.pkl.

Usage:
    # Train on default S&P 500 universe (downloads ~500 tickers × 5 years)
    python scripts/train_ml_model.py

    # Train on a custom universe
    python scripts/train_ml_model.py --symbols AAPL MSFT GOOG AMZN NVDA

    # Limit number of symbols (for a quick sanity-check run)
    python scripts/train_ml_model.py --max-symbols 50

    # Use a custom output path
    python scripts/train_ml_model.py --output-path models/my_model.pkl

The trained model is saved as a dict:
    {
        "model": <LGBMClassifier>,
        "feature_names": [...],
        "n_features": 72,
        "version": "1.0",
        "trained_date": "YYYY-MM-DD",
        "train_accuracy": ...,
        "val_accuracy": ...,
        "n_train_samples": ...,
        "n_val_samples": ...,
        "universe_size": ...,
    }
"""

import argparse
import logging
import os
import pickle
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.alpha_features import (
    FEATURE_NAMES, MKT_FEATURE_NAMES, FUND_FEATURE_NAMES,
    MACRO_FEATURE_NAMES, OPTIONS_FEATURE_NAMES, ANALYST_FEATURE_NAMES,
    ENRICHMENT_FEATURE_NAMES, XSEC_FEATURE_NAMES,
    compute_alpha_features, TOTAL_FEATURES,
    precompute_mkt_context, build_fund_daily, get_fund_features_for_date,
    precompute_vix_daily, get_macro_features_for_date,
)

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

HOLD_DAYS = 20          # Forward return horizon
MIN_HISTORY_BARS = 120  # Minimum bars to compute features
LOOKBACK_YEARS = 5      # How many years of history to download
STEP_DAYS = 10          # Compute features every N bars — must be >= hold_days/2 to limit label overlap
DEAD_BAND = 0.005       # Skip samples where |excess_return vs peers| < this threshold
CROSS_SECTION = True    # Use market-neutral labels (return vs median peer on same date)
MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "lgbm_alpha158.pkl"
ENSEMBLE_OUTPUT_PATH = PROJECT_ROOT / "models" / "lgbm_ensemble.pkl"

# ── Universe: ~150 high-liquidity names across 10 sectors ─────────────────────
# Curated for data quality + coverage across sectors for sector-aware CV labels.
FALLBACK_UNIVERSE = [
    # Technology (30)
    "AAPL", "MSFT", "NVDA", "GOOG", "AMZN", "META", "TSLA", "AVGO", "ORCL", "CRM",
    "ADBE", "AMD", "NFLX", "CSCO", "TXN", "NOW", "QCOM", "AMAT", "PANW", "CRWD",
    "PLTR", "SHOP", "UBER", "ABNB", "TTD", "INTU", "WDAY", "FTNT", "SNPS", "CDNS",
    # Healthcare (20)
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "DHR", "PFE", "AMGN",
    "GILD", "REGN", "VRTX", "ISRG", "SYK", "MDT", "ZTS", "ELV", "CI", "DXCM",
    # Financials (20)
    "JPM", "V", "MA", "BAC", "GS", "MS", "BLK", "SPGI", "AXP", "PNC",
    "CME", "ICE", "USB", "SCHW", "BK", "TFC", "COF", "MCO", "MSCI", "PYPL",
    # Consumer Discretionary (15)
    "HD", "MCD", "NKE", "BKNG", "TJX", "SBUX", "LOW", "CMG", "ORLY", "AZO",
    "ROST", "MAR", "HLT", "LULU", "DHI",
    # Consumer Staples (12)
    "PG", "KO", "COST", "WMT", "PM", "MO", "MDLZ", "CL", "KMB", "GIS", "STZ", "MNST",
    # Industrials (15)
    "GE", "CAT", "BA", "RTX", "HON", "DE", "UPS", "UNP", "LMT", "GD",
    "FDX", "ITW", "ETN", "CTAS", "PCAR",
    # Energy (12)
    "XOM", "CVX", "EOG", "SLB", "COP", "MPC", "PSX", "VLO", "OXY", "HAL", "BKR", "WMB",
    # Communication (8)
    "T", "VZ", "DIS", "CMCSA", "TMUS", "EA", "TTWO", "CHTR",
    # Real Estate / Utilities (10)
    "PLD", "AMT", "EQIX", "SPG", "NEE", "SO", "DUK", "AEP", "DLR", "PSA",
    # Materials (8)
    "LIN", "APD", "SHW", "ECL", "NEM", "FCX", "NUE", "VMC",
    # ── Anti-survivorship: former large-caps that declined / were removed ──────
    # Including these teaches the model what failure looks like and reduces
    # upward bias from training only on current winners.
    "INTC",   # Intel — major underperformer vs peers (2021-2025)
    "WBA",    # Walgreens — removed from Dow, severe decline
    "VFC",    # VF Corp — dividend cut, heavy debt, -80% drawdown
    "PARA",   # Paramount — streaming losses, activist pressure
    "MPW",    # Medical Properties Trust — fraud allegations, -85%
    "SVB",    # Silicon Valley Bank — failed 2023 (price→0 useful signal)
    "FRC",    # First Republic — failed 2023
    "SI",     # Silvergate Capital — crypto bank collapse
    "BBBY",   # Bed Bath & Beyond — bankruptcy 2023
    "RIDE",   # Lordstown Motors — EV fraud, delisted
    "WISH",   # ContextLogic — -98% from peak
]  # ~165 total (includes anti-survivorship names)

# Sector labels for sector-aware cross-sectional labeling
SECTOR_MAP: dict[str, str] = {
    **{s: "tech" for s in [
        "AAPL", "MSFT", "NVDA", "GOOG", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "ORCL",
        "CRM", "ADBE", "AMD", "NFLX", "CSCO", "ACN", "IBM", "TXN", "NOW", "INTC",
        "QCOM", "AMAT", "ADI", "LRCX", "KLAC", "SNPS", "CDNS", "MRVL", "PANW", "CRWD",
        "WDAY", "FTNT", "ZS", "DDOG", "NET", "MDB", "SNOW", "HUBS", "PLTR", "SHOP",
        "TWLO", "UBER", "ABNB", "TTD", "INTU", "MCHP", "ON", "NXPI", "MPWR",
    ]},
    **{s: "health" for s in [
        "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "DHR", "PFE", "AMGN",
        "GILD", "REGN", "VRTX", "ISRG", "SYK", "BSX", "MDT", "ZTS", "ELV", "CI",
        "HUM", "BDX", "EW", "DXCM", "IDXX", "IQV", "A", "BIIB", "MRNA", "ILMN",
    ]},
    **{s: "financials" for s in [
        "JPM", "V", "MA", "BAC", "GS", "MS", "BLK", "SPGI", "AXP", "PNC",
        "CB", "CME", "ICE", "AON", "MMC", "USB", "SCHW", "BK", "AIG", "MET",
        "TFC", "COF", "FIS", "FISV", "GPN", "MCO", "MSCI", "TROW", "PYPL", "BRK-B",
    ]},
    **{s: "cons_disc" for s in [
        "HD", "MCD", "NKE", "BKNG", "TJX", "SBUX", "LOW", "CMG", "ORLY", "AZO",
        "ROST", "DHI", "LEN", "MAR", "HLT", "YUM", "DPZ", "POOL", "DECK", "LULU", "F", "GM",
    ]},
    **{s: "cons_staples" for s in [
        "PG", "KO", "PEP", "COST", "WMT", "PM", "MO", "MDLZ", "CL", "EL",
        "KMB", "GIS", "HSY", "STZ", "MNST", "CLX", "KHC", "KDP",
    ]},
    **{s: "industrials" for s in [
        "GE", "CAT", "BA", "RTX", "HON", "DE", "UPS", "UNP", "LMT", "GD",
        "NOC", "FDX", "EMR", "ITW", "WM", "ETN", "PH", "ROK", "IR", "CTAS",
        "FAST", "PCAR", "ODFL", "CSX", "NSC", "GWW", "AME", "VRSK", "RSG", "XYL", "ADP",
    ]},
    **{s: "energy" for s in [
        "XOM", "CVX", "EOG", "SLB", "COP", "MPC", "PSX", "VLO", "OXY",
        "DVN", "HAL", "FANG", "BKR", "KMI", "WMB", "OKE", "TRGP", "ET",
    ]},
    **{s: "comm" for s in [
        "T", "VZ", "DIS", "CMCSA", "CHTR", "TMUS", "EA", "TTWO", "MTCH", "LYV",
    ]},
    **{s: "reut" for s in [
        "PLD", "AMT", "CCI", "EQIX", "SPG", "O", "DLR", "WELL", "PSA", "ARE",
        "NEE", "SO", "DUK", "AEP", "D", "SRE", "EXC", "XEL", "ED", "WEC",
    ]},
    **{s: "materials" for s in [
        "LIN", "APD", "SHW", "ECL", "DD", "NEM", "FCX", "NUE", "VMC", "MLM",
    ]},
    # Anti-survivorship additions
    **{s: "tech" for s in ["INTC", "RIDE", "WISH"]},
    **{s: "cons_staples" for s in ["WBA"]},
    **{s: "cons_disc" for s in ["BBBY", "VFC"]},
    **{s: "comm" for s in ["PARA"]},
    **{s: "reut" for s in ["MPW"]},
    **{s: "financials" for s in ["SVB", "FRC", "SI"]},
}


# ── Universe fetching ─────────────────────────────────────────────────────────

def _get_sp500_symbols() -> list[str]:
    """Fetch S&P 500 components from Wikipedia."""
    try:
        import yfinance as yf
        screener = yf.Screener()
        screener.set_predefined_body("most_actives")
        screener.set_params({"count": 250})
        result = screener.response
        if result and "quotes" in result:
            symbols = [q["symbol"] for q in result["quotes"] if "symbol" in q]
            if symbols:
                logger.info(f"Got {len(symbols)} symbols from yfinance Screener")
                return symbols
    except Exception as e:
        logger.debug(f"Screener failed: {e}")

    # Try Wikipedia
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        df = tables[0]
        symbols = df["Symbol"].str.replace(".", "-", regex=False).tolist()
        logger.info(f"Got {len(symbols)} symbols from Wikipedia")
        return symbols
    except Exception as e:
        logger.debug(f"Wikipedia scrape failed: {e}")

    logger.warning("Using fallback universe")
    return FALLBACK_UNIVERSE


# ── Data downloading ──────────────────────────────────────────────────────────

def download_history(symbols: list[str], years: int = LOOKBACK_YEARS) -> dict[str, pd.DataFrame]:
    """Download OHLCV history for each symbol."""
    import yfinance as yf

    end = datetime.today()
    start = end - timedelta(days=int(years * 365.25))

    logger.info(f"Downloading {len(symbols)} symbols from {start.date()} to {end.date()}")

    history: dict[str, pd.DataFrame] = {}
    batch_size = 50

    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        pct = (i + len(batch)) / len(symbols) * 100
        logger.info(f"  Downloading batch {i // batch_size + 1}: {len(batch)} tickers ({pct:.0f}%)")

        try:
            raw = yf.download(
                batch,
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception as e:
            logger.warning(f"Batch download failed: {e}")
            continue

        if raw.empty:
            continue

        # Handle multi-symbol vs single-symbol download format
        if isinstance(raw.columns, pd.MultiIndex):
            for sym in batch:
                try:
                    sym_df = raw.xs(sym, axis=1, level=1) if sym in raw.columns.get_level_values(1) else None
                    if sym_df is not None and not sym_df.empty and len(sym_df.dropna()) >= MIN_HISTORY_BARS:
                        history[sym] = sym_df.dropna()
                except Exception:
                    pass
        else:
            # Single symbol case (batch of 1)
            if len(batch) == 1 and not raw.empty and len(raw.dropna()) >= MIN_HISTORY_BARS:
                history[batch[0]] = raw.dropna()

    logger.info(f"Downloaded usable history for {len(history)}/{len(symbols)} symbols")
    return history


# ── Fundamental data download ─────────────────────────────────────────────────

def download_fundamentals(symbols: list[str], years: int = 8) -> dict[str, pd.DataFrame]:
    """Fetch quarterly financials for each symbol and return daily forward-filled DataFrames.

    Uses build_fund_daily() from alpha_features. Symbols with insufficient quarterly
    history (< 5 quarters) are skipped silently.
    """
    logger.info(f"Downloading fundamental data for {len(symbols)} symbols…")
    result: dict[str, pd.DataFrame] = {}
    failed = 0
    for i, sym in enumerate(symbols):
        df = build_fund_daily(sym, years=years)
        if df is not None:
            result[sym] = df
        else:
            failed += 1
        if (i + 1) % 20 == 0:
            logger.info(f"  Fundamentals: {i + 1}/{len(symbols)} ({len(result)} ok, {failed} skipped)")
    logger.info(f"Fundamental data ready for {len(result)}/{len(symbols)} symbols")
    return result


# ── Feature + label generation ────────────────────────────────────────────────

def download_analyst_snapshot(symbols: list[str]) -> dict[str, dict]:
    """Fetch analyst intelligence for each symbol, return as {sym: feature_dict}.

    These are point-in-time snapshots (beat_rate, consensus don't change daily),
    so one fetch per symbol per training run is sufficient.
    """
    logger.info(f"Downloading analyst intelligence for {len(symbols)} symbols…")
    from src.data.analyst import AnalystIntelligenceFetcher
    fetcher = AnalystIntelligenceFetcher()
    result: dict[str, dict] = {}
    ok = 0
    for i, sym in enumerate(symbols):
        try:
            intel = fetcher.fetch(sym)
            feats: dict[str, float] = {}
            br = intel.beat_rate
            feats["ANLST_BEAT_RATE"] = float(br / 100.0) if br is not None else 0.0
            avgsp = intel.avg_surprise_pct
            feats["ANLST_AVG_SURPRISE"] = float(avgsp / 100.0) if avgsp is not None else 0.0
            nu = intel.net_upgrades_90d
            feats["ANLST_NET_UPGRADES"] = float(max(-1, min(1, nu))) if nu is not None else 0.0
            rdist = intel.recommendations_dist
            if rdist:
                sb, b, h, s, ss = (rdist.get(k, 0) for k in ("strongBuy", "buy", "hold", "sell", "strongSell"))
                total = sb + b + h + s + ss
                feats["ANLST_CONSENSUS"] = (sb * 1.0 + b * 0.75 + h * 0.5 + s * 0.25) / total if total > 0 else 0.0
            else:
                feats["ANLST_CONSENSUS"] = 0.0
            result[sym] = feats
            ok += 1
        except Exception:
            result[sym] = {f: 0.0 for f in ANALYST_FEATURE_NAMES}
        if (i + 1) % 30 == 0:
            logger.info(f"  Analyst: {i + 1}/{len(symbols)} ({ok} ok)")
    logger.info(f"Analyst data ready for {ok}/{len(symbols)} symbols")
    return result


def build_training_dataset(
    history: dict[str, pd.DataFrame],
    spy_df: pd.DataFrame | None = None,
    fundamentals: dict[str, pd.DataFrame] | None = None,
    vix_daily: pd.DataFrame | None = None,
    analyst_data: dict[str, dict] | None = None,
    hold_days: int = HOLD_DAYS,
    step_days: int = STEP_DAYS,
    dead_band: float = DEAD_BAND,
    cross_section: bool = CROSS_SECTION,
    sector_map: dict[str, str] | None = None,
    quintile_labels: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Compute rolling Alpha158 features with forward-return labels.

    When cross_section=True (default), uses market-neutral labels comparing each
    stock's forward return to its sector peers (sector_map required; falls back to
    market-wide median when sector has < 6 peers on a date).

    When quintile_labels=True, only the top 20% (label=1) and bottom 20% (label=0)
    of excess returns per date/sector are kept; the middle 60% is discarded.
    This produces cleaner, more decisive training signal.

    When cross_section=False, labels are raw direction (up=1, down=0).

    Returns:
        (X, y, dates) where X has shape (n_samples, n_features), y is binary,
        and dates is a Series of ISO date strings for chronological sorting.
    """
    # ── Precompute SPY market regime context (vectorised) ─────────────────────
    _neutral_mkt = pd.Series({f: 0.0 for f in MKT_FEATURE_NAMES})
    mkt_by_date: dict[str, pd.Series] = precompute_mkt_context(spy_df) if spy_df is not None else {}
    if mkt_by_date:
        logger.info(f"SPY market context available for {len(mkt_by_date)} dates")
    else:
        logger.warning("SPY data unavailable — MKT_* features will be 0.0")

    # ── Pass 1: collect raw (sym, date, features, return) per bar ─────────────
    raw: list[tuple[str, str, pd.Series, float, float]] = []  # (sym, date_str, features, fwd_return, atr_pct)
    fund_coverage = 0

    for sym, df in history.items():
        df = df.copy()
        closes = df["Close"].values
        fund_daily = (fundamentals or {}).get(sym)  # None if not downloaded

        start_idx = MIN_HISTORY_BARS
        end_idx = len(df) - hold_days - 1
        if end_idx <= start_idx:
            continue

        for idx in range(start_idx, end_idx, step_days):
            future_close = closes[idx + hold_days]
            current_close = closes[idx]
            fwd_return = (future_close - current_close) / current_close

            slice_df = df.iloc[max(0, idx - 300): idx + 1]
            feats = compute_alpha_features(slice_df, min_bars=MIN_HISTORY_BARS)
            if feats is None:
                continue

            date_val = df.index[idx]
            date_str = date_val.strftime("%Y-%m-%d") if hasattr(date_val, "strftime") else str(date_val)[:10]

            # Overwrite MKT_* slots with actual SPY regime values
            mkt_ctx = mkt_by_date.get(date_str, _neutral_mkt)
            feats.update(mkt_ctx)

            # Overwrite FUND_* slots with point-in-time fundamental values
            fund_ctx = get_fund_features_for_date(fund_daily, date_str)
            if any(v != 0.0 for v in fund_ctx.values()):
                fund_coverage += 1
            feats.update(fund_ctx)

            # Overwrite MACRO_* slots (VIX is date-varying)
            macro_ctx = get_macro_features_for_date(vix_daily, date_str)
            feats.update(macro_ctx)

            # Overwrite ANLST_* slots (analyst data is snapshot, same for all dates)
            if analyst_data and sym in analyst_data:
                feats.update(analyst_data[sym])

            # Recompute interaction terms now that all base features are populated
            feats["IX_RSI_x_ATR"] = feats.get("RSI14", 0) * feats.get("ATR_PCT", 0)
            feats["IX_MOM_x_VOL"] = feats.get("MOM_12_1", 0) * feats.get("STD_60", 0)
            feats["IX_MKT_x_BETA"] = feats.get("MKT_ROC_60", 0) * feats.get("BETA_60", 0)
            feats["IX_VALUE_x_GROWTH"] = feats.get("FUND_NET_MARGIN", 0) * feats.get("FUND_REV_GROWTH", 0)
            feats["IX_FLOW_x_MOM"] = feats.get("VMA_5", 0) * feats.get("ROC_20", 0)

            atr_pct = float(feats.get("ATR_PCT", dead_band / 0.3))  # used for adaptive dead band
            raw.append((sym, date_str, feats, fwd_return, atr_pct))

    logger.info(f"Fundamental features populated for {fund_coverage}/{len(raw)} bars")

    if not raw:
        raise ValueError("No training samples generated — check history and min_bars setting")

    # ── Pass 2: compute excess returns (regression target) ────────────────────
    # We always produce a CONTINUOUS target (excess return), not binary labels.
    # The quintile_labels flag still acts as a filter (only top/bottom 20% kept)
    # but the stored value is the raw excess return, not 0/1.
    all_X: list[pd.Series] = []
    all_y_cont: list[float] = []
    all_dates: list[str] = []
    all_syms:  list[str] = []
    skipped = 0

    if cross_section:
        # Build per-date market-wide median (fallback)
        date_all_returns: dict[str, list[float]] = {}
        for sym, date_str, _, fwd_return, _atr in raw:
            date_all_returns.setdefault(date_str, []).append(fwd_return)
        date_mkt_median = {d: float(np.median(v)) for d, v in date_all_returns.items()}

        # Build per-(date, sector) returns for sector-aware median
        date_sector_returns: dict[tuple[str, str], list[float]] = {}
        if sector_map:
            for sym, date_str, _, fwd_return, _atr in raw:
                sec = sector_map.get(sym, "other")
                date_sector_returns.setdefault((date_str, sec), []).append(fwd_return)

        def _get_median(sym: str, date_str: str) -> float:
            if sector_map:
                sec = sector_map.get(sym, "other")
                grp = date_sector_returns.get((date_str, sec), [])
                if len(grp) >= 6:
                    return float(np.median(grp))
            return date_mkt_median.get(date_str, 0.0)

        if quintile_labels:
            # Keep only top/bottom quintile; store the actual excess return value
            date_sector_excesses: dict[tuple[str, str], list[float]] = {}
            for sym, date_str, _, fwd_return, _atr in raw:
                sec = (sector_map.get(sym, "other") if sector_map else "all")
                median = _get_median(sym, date_str)
                excess = fwd_return - median
                date_sector_excesses.setdefault((date_str, sec), []).append(excess)
            date_sector_p20 = {k: float(np.percentile(v, 20)) for k, v in date_sector_excesses.items()}
            date_sector_p80 = {k: float(np.percentile(v, 80)) for k, v in date_sector_excesses.items()}

            for sym, date_str, feats, fwd_return, atr_pct in raw:
                sec = (sector_map.get(sym, "other") if sector_map else "all")
                median = _get_median(sym, date_str)
                excess = fwd_return - median
                p20 = date_sector_p20.get((date_str, sec), -dead_band)
                p80 = date_sector_p80.get((date_str, sec), dead_band)
                if excess >= p80 or excess <= p20:
                    all_X.append(feats)
                    all_y_cont.append(excess)
                    all_dates.append(date_str)
                    all_syms.append(sym)
                else:
                    skipped += 1
        else:
            for sym, date_str, feats, fwd_return, atr_pct in raw:
                excess = fwd_return - _get_median(sym, date_str)
                # Adaptive dead band: scale by per-stock ATR (0.3 × ATR_PCT)
                # High-vol stocks need larger moves to be signal; low-vol stocks keep fixed floor
                adaptive_db = max(dead_band, 0.3 * atr_pct) if dead_band > 0 else 0.0
                if adaptive_db > 0 and abs(excess) < adaptive_db:
                    skipped += 1
                    continue
                all_X.append(feats)
                all_y_cont.append(excess)
                all_dates.append(date_str)
                all_syms.append(sym)
    else:
        for sym, date_str, feats, fwd_return, atr_pct in raw:
            adaptive_db = max(dead_band, 0.3 * atr_pct) if dead_band > 0 else 0.0
            if adaptive_db > 0 and abs(fwd_return) < adaptive_db:
                skipped += 1
                continue
            all_X.append(feats)
            all_y_cont.append(fwd_return)
            all_dates.append(date_str)
            all_syms.append(sym)

    X = pd.DataFrame(all_X, columns=FEATURE_NAMES)
    y_cont = pd.Series(all_y_cont, name="excess_return", dtype=float)
    dates_s = pd.Series(all_dates, name="date")
    syms_s  = pd.Series(all_syms, name="symbol")

    # ── Pass 3: cross-sectional rank features ─────────────────────────────────
    # For each (date, sector) group, compute within-group percentile ranks of
    # key features. These are more predictive than raw values because they
    # represent relative attractiveness vs peers.
    logger.info("Computing cross-sectional rank features…")
    sector_s = syms_s.map(lambda s: (sector_map or {}).get(s, "other"))
    group_keys = list(zip(dates_s, sector_s))

    # Build lookup of feature values per (date, sector) for ranking
    rank_feats = {"PEER_MOM_RANK": "ROC_20", "PEER_VALUE_RANK": "FUND_NET_MARGIN",
                  "PEER_VOL_RANK": "STD_20"}
    for rank_name, src_feat in rank_feats.items():
        if src_feat not in X.columns:
            X[rank_name] = 0.5
            continue
        src_vals = X[src_feat].values
        # Group by (date, sector) — build dict of {key: [indices]}
        grp_idx: dict[tuple, list[int]] = {}
        for i, key in enumerate(group_keys):
            grp_idx.setdefault(key, []).append(i)
        # Compute percentile rank within each group
        ranks = np.full(len(X), 0.5)
        for key, idxs in grp_idx.items():
            if len(idxs) < 3:  # too few peers — leave at 0.5
                continue
            vals = src_vals[idxs]
            # scipy rankdata with pct
            from scipy.stats import rankdata
            pct_ranks = rankdata(vals, method="average") / len(vals)
            for j, idx in enumerate(idxs):
                ranks[idx] = pct_ranks[j]
        X[rank_name] = ranks

    label_scheme = ("sector-quintile" if (cross_section and quintile_labels and sector_map)
                    else "quintile" if (cross_section and quintile_labels)
                    else "sector-xsec" if (cross_section and sector_map)
                    else "cross-section" if cross_section
                    else "absolute")
    logger.info(
        f"Dataset ({label_scheme} regression, {hold_days}d): {len(X)} samples, {X.shape[1]} features, "
        f"y_mean={y_cont.mean():.4f}  y_std={y_cont.std():.4f}  (skipped: {skipped})"
    )
    return X, y_cont, dates_s


# ── Training ──────────────────────────────────────────────────────────────────

def _cpcv_splits(n: int, n_groups: int = 6, n_test_groups: int = 2, purge_gap: int = HOLD_DAYS):
    """Purged Combinatorial Cross-Validation (CPCV) splits.

    Divides n samples into n_groups equal-sized groups, then generates
    C(n_groups, n_test_groups) splits where n_test_groups are test and the
    rest are train (with purge gap applied at each boundary).

    With n_groups=6, n_test_groups=2: C(6,2)=15 test periods vs 3 from walk-forward.
    Provides much better CV estimate and uses all data as validation at least once.
    """
    from itertools import combinations
    group_size = n // n_groups
    # Group boundaries
    groups = [np.arange(i * group_size, min((i + 1) * group_size, n)) for i in range(n_groups)]

    for test_combo in combinations(range(n_groups), n_test_groups):
        test_idx = np.concatenate([groups[i] for i in test_combo])
        train_groups = [g for i, g in enumerate(groups) if i not in test_combo]

        # Purge: for each train group adjacent to a test group, drop `purge_gap` samples
        # from the end (if train group precedes test group) or start (if it follows)
        test_set = set(test_idx)
        min_test, max_test = test_idx.min(), test_idx.max()
        purged_train = []
        for g in train_groups:
            g_max = g.max()
            g_min = g.min()
            if g_max < min_test:
                # train group precedes test — purge end
                purged_train.append(g[g < g_max - purge_gap + 1])
            elif g_min > max_test:
                # train group follows test — purge start
                purged_train.append(g[g > g_min + purge_gap - 1])
            else:
                purged_train.append(g)

        if not purged_train:
            continue
        train_idx = np.concatenate(purged_train)
        train_idx = np.array(sorted(set(train_idx) - test_set))
        if len(train_idx) < 100 or len(test_idx) < 50:
            continue
        yield train_idx, test_idx


def _cv_score_regression(X, y, params, purge_gap=HOLD_DAYS, sample_weights=None):
    """Evaluate regressor params via CPCV, return mean Spearman IC."""
    import lightgbm as lgb
    ics = []
    for tr_idx, va_idx in _cpcv_splits(len(X), n_groups=6, n_test_groups=2, purge_gap=purge_gap):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        sw_tr = sample_weights[tr_idx] if sample_weights is not None else None
        m = lgb.LGBMRegressor(**params)
        m.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(30, verbose=False)])
        preds = m.predict(X_va)
        ic_val, _ = spearmanr(preds, y_va.values)
        ics.append(float(ic_val) if not np.isnan(ic_val) else 0.0)
    return float(np.mean(ics)) if ics else 0.0


def _stability_select_features(X, y, params, sample_weights, n_bootstrap=20, keep_pct=0.5):
    """Feature stability selection via bootstrap.

    Runs n_bootstrap fits on 80% random subsamples of the training data,
    tracks how many times each feature has non-zero importance, and keeps
    features that appear in at least keep_pct fraction of fits.

    More robust than single-pass zero-importance pruning.
    """
    import lightgbm as lgb
    n = len(X)
    feature_counts = np.zeros(X.shape[1])
    rng = np.random.default_rng(42)

    for _ in range(n_bootstrap):
        boot_idx = rng.choice(n, size=int(n * 0.80), replace=False)
        boot_idx = np.sort(boot_idx)
        X_b = X.iloc[boot_idx]
        y_b = y.iloc[boot_idx]
        sw_b = sample_weights[boot_idx] if sample_weights is not None else None
        scout = lgb.LGBMRegressor(**params)
        scout.fit(X_b, y_b, sample_weight=sw_b)
        feature_counts += (scout.feature_importances_ > 0).astype(float)

    stable_mask = feature_counts >= (n_bootstrap * keep_pct)
    keep = [name for name, keep_flag in zip(X.columns.tolist(), stable_mask) if keep_flag]
    dropped = X.shape[1] - len(keep)
    return keep, dropped


def _shap_prune_features(
    model,
    X_val: pd.DataFrame,
    feature_names: list[str],
    drop_pct: float = 0.25,
) -> tuple[list[str], int]:
    """Remove bottom drop_pct features by mean |SHAP| value.

    Returns (kept_feature_names, n_dropped).
    Falls back gracefully if shap is not installed.
    """
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_val)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        threshold = np.quantile(mean_abs_shap, drop_pct)
        keep = [f for f, s in zip(feature_names, mean_abs_shap) if s > threshold]
        dropped = len(feature_names) - len(keep)
        return keep, dropped
    except ImportError:
        logger.warning("shap not installed — skipping SHAP pruning")
        return feature_names, 0
    except Exception as e:
        logger.warning(f"SHAP pruning failed: {e}")
        return feature_names, 0


def train_model(
    X: pd.DataFrame,
    y: pd.Series,          # continuous excess return (regression target)
    dates: pd.Series,
    hold_days: int = HOLD_DAYS,
    walk_forward: bool = True,
    quantile_transform: bool = True,
    optuna_trials: int = 0,
    feature_prune: bool = True,
    shap_prune: bool = False,
) -> dict:
    """Train LightGBM regressor with CPCV, stability selection, return-weighting, and Optuna HPO.

    Pipeline:
    1. Sort chronologically; winsorize target at ±3σ.
    2. Combined sample weight = time_decay × |excess_return|.
    3. Quantile-transform features (fitted on train split only).
    4. Optuna HPO using CPCV Spearman IC as objective (expanded search space).
    5. Feature stability selection: 20 bootstrap fits, keep features stable in >50%.
    6. CPCV (C(6,2)=15 folds) for CV metrics and adaptive feature gating.
    7. Adaptive gating: drop features with negative IC in majority of CV folds.
    8. Train final model on 80% chronological split.
    9. Save pred_scaler (QuantileTransformer on train predictions) for inference scoring.

    Returns a dict with model + metadata.
    """
    try:
        import lightgbm as lgb
        from sklearn.preprocessing import QuantileTransformer
    except ImportError as e:
        raise ImportError(f"Missing dependency: {e}. Run: pip install lightgbm scikit-learn")

    feature_names = list(X.columns.tolist())

    # Sort chronologically
    sort_idx = np.argsort(dates.values)
    X = X.iloc[sort_idx].reset_index(drop=True)
    y = y.iloc[sort_idx].reset_index(drop=True)

    # ── Winsorise target at ±3σ ───────────────────────────────────────────────
    y_std = float(y.std())
    y_mean = float(y.mean())
    clip_lo, clip_hi = y_mean - 3 * y_std, y_mean + 3 * y_std
    y_clipped = y.clip(clip_lo, clip_hi)
    logger.info(f"Target winsorised: [{clip_lo:.4f}, {clip_hi:.4f}]  "
                f"n_clipped={int((y != y_clipped).sum())}")

    # ── Combined sample weight: time_decay × |excess_return| ─────────────────
    n = len(X)
    decay_lambda = np.log(2) / (n * 0.30)  # gentler decay: half-life = 30% of dataset
    time_weights = np.exp(decay_lambda * np.arange(n))
    return_weights = np.abs(y_clipped.values) + 1e-6   # add epsilon so zero-return samples kept
    sample_weights = time_weights * return_weights
    sample_weights /= sample_weights.mean()
    logger.info(f"Sample weights: oldest={sample_weights[0]:.3f}  newest={sample_weights[-1]:.3f}  "
                f"return_range=[{return_weights.min():.4f}, {return_weights.max():.4f}]")

    # ── Quantile transform (fitted on train portion only) ────────────────────
    qt: QuantileTransformer | None = None
    if quantile_transform:
        split_idx_qt = int(n * 0.80)
        qt = QuantileTransformer(n_quantiles=min(1000, split_idx_qt),
                                 output_distribution="uniform", random_state=42)
        qt.fit(X.iloc[:split_idx_qt])
        X = pd.DataFrame(qt.transform(X), columns=feature_names)
        logger.info(f"Quantile transform applied (n_quantiles={qt.n_quantiles_})")

    # Default regressor hyperparams — conservative for cross-regime generalization
    model_params = dict(
        n_estimators=800,
        learning_rate=0.03,
        objective="huber",
        alpha=0.9,           # Huber alpha — focus on upper end of loss distribution
        num_leaves=25,       # More leaves → finer cross-sectional differentiation
        max_depth=5,
        min_child_samples=80,   # Reduced from 200 → sharper per-stock predictions
        min_gain_to_split=0.02, # Reduced from 0.05 → allow more splits
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=1.5,      # Reduced from 5.0 → less L2 compression
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    # ── Optuna HPO: expanded search space ────────────────────────────────────
    if optuna_trials > 0:
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            logger.warning("optuna not installed — skipping HPO.")
            optuna_trials = 0

    if optuna_trials > 0:
        logger.info(f"Optuna HPO: {optuna_trials} trials (CPCV Spearman IC, regressor, {hold_days}d)")

        # Horizon-specific search ranges
        if hold_days <= 5:
            lr_range = (0.01, 0.15)
            n_est_range = (200, 1500)
        elif hold_days >= 60:
            lr_range = (0.005, 0.05)
            n_est_range = (500, 3000)
        else:
            lr_range = (0.005, 0.1)
            n_est_range = (300, 3000)

        def _objective(trial):
            p = dict(model_params)
            p["num_leaves"]          = trial.suggest_int("num_leaves", 15, 63)
            p["min_child_samples"]   = trial.suggest_int("min_child_samples", 30, 250)
            p["learning_rate"]       = trial.suggest_float("learning_rate", lr_range[0], lr_range[1], log=True)
            p["reg_lambda"]          = trial.suggest_float("reg_lambda", 0.1, 10.0, log=True)
            p["reg_alpha"]           = trial.suggest_float("reg_alpha", 0.01, 2.0, log=True)
            p["subsample"]           = trial.suggest_float("subsample", 0.5, 1.0)
            p["colsample_bytree"]    = trial.suggest_float("colsample_bytree", 0.4, 1.0)
            p["max_depth"]           = trial.suggest_int("max_depth", 3, 8)
            p["min_gain_to_split"]   = trial.suggest_float("min_gain_to_split", 0.0, 0.1)
            p["n_estimators"]        = trial.suggest_int("n_estimators", n_est_range[0], n_est_range[1])
            p["max_bin"]             = trial.suggest_int("max_bin", 127, 511)
            p["alpha"]               = trial.suggest_float("alpha", 0.7, 0.99)
            return _cv_score_regression(X, y_clipped, p, purge_gap=hold_days,
                                        sample_weights=sample_weights)

        # Persistent SQLite storage for resume/analysis
        _models_dir = Path(__file__).resolve().parent.parent / "models"
        _models_dir.mkdir(parents=True, exist_ok=True)
        _study_db = f"sqlite:///{_models_dir / 'optuna_study.db'}"
        study = optuna.create_study(
            direction="maximize",
            study_name=f"lgbm_{hold_days}d",
            storage=_study_db,
            load_if_exists=True,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
        )
        study.optimize(_objective, n_trials=optuna_trials, show_progress_bar=False)
        best = study.best_params
        logger.info(f"Optuna best IC={study.best_value:.4f} ({len(study.trials)} total trials): {best}")
        model_params.update(best)

    # ── Drop noisy single-bar features before selection ──────────────────────
    # KBAR features (candlestick shapes) are pure noise at 20d+ prediction horizons.
    # Single-bar overnight/reversal proxies also add noise at longer horizons.
    NOISE_FEATURES = {"KMID", "KLEN", "KUP", "KLOW", "KSFT",
                      "EARN_RECENT_GAP", "REV_OVERNIGHT_GAP_5D",
                      "MOM_QUALITY", "MOM_ACCEL", "DRAWDOWN_POS", "VOLATILITY_REGIME"}
    noise_to_drop = [f for f in NOISE_FEATURES if f in feature_names]
    if noise_to_drop:
        logger.info(f"Dropping {len(noise_to_drop)} single-bar noise features: {noise_to_drop}")
        feature_names = [f for f in feature_names if f not in NOISE_FEATURES]
        X = X[feature_names]

    # ── Feature stability selection (20 bootstrap fits) ───────────────────────
    if feature_prune and len(X) > 500:
        keep, dropped = _stability_select_features(
            X, y_clipped, model_params, sample_weights, n_bootstrap=20, keep_pct=0.5
        )
        if dropped > 0 and len(keep) >= 10:
            logger.info(f"Stability selection: {dropped} unstable features dropped "
                        f"({len(keep)} retained)")
            X = X[keep]
            feature_names = keep

    # ── CPCV: C(6,2)=15 folds ─────────────────────────────────────────────────
    cv_metrics: list[dict] = []
    # Per-feature IC accumulator for adaptive gating
    feat_ic_per_fold: dict[str, list[float]] = {f: [] for f in feature_names}

    if walk_forward and len(X) >= 300:
        splits = list(_cpcv_splits(len(X), n_groups=6, n_test_groups=2, purge_gap=hold_days))
        logger.info(f"CPCV: {len(splits)} folds (C(6,2), purge_gap={hold_days})")

        for fold, (tr_idx, va_idx) in enumerate(splits):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y_clipped.iloc[tr_idx], y_clipped.iloc[va_idx]
            sw_tr = sample_weights[tr_idx]
            m = lgb.LGBMRegressor(**model_params)
            m.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va)],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
            preds = m.predict(X_va)
            ic_val, _ = spearmanr(preds, y_va.values)
            ic_val = float(ic_val) if not np.isnan(ic_val) else 0.0
            cv_metrics.append({"ic": ic_val, "n_train": len(tr_idx), "n_val": len(va_idx)})

            # Per-feature IC: shuffle each feature and measure IC drop
            if fold < 5:  # only compute on first 5 folds (expensive)
                rng = np.random.default_rng(fold)
                for feat in feature_names:
                    X_va_shuf = X_va.copy()
                    X_va_shuf[feat] = rng.permutation(X_va_shuf[feat].values)
                    preds_shuf = m.predict(X_va_shuf)
                    ic_shuf, _ = spearmanr(preds_shuf, y_va.values)
                    feat_ic_per_fold[feat].append(float(ic_shuf) if not np.isnan(ic_shuf) else 0.0)

        if cv_metrics:
            cv_ic = float(np.mean([m["ic"] for m in cv_metrics]))
            cv_ic_std = float(np.std([m["ic"] for m in cv_metrics]))
            ic_sharpe = cv_ic / (cv_ic_std + 1e-8)
            logger.info(f"CPCV mean IC={cv_ic:.4f}  std={cv_ic_std:.4f}  "
                        f"IC-Sharpe={ic_sharpe:.2f}  ({len(cv_metrics)} folds)")

    # ── Adaptive feature gating: drop features consistently hurting IC ────────
    if feat_ic_per_fold and feature_prune:
        # Features where shuffling IMPROVES IC mean the feature is harmful
        # (avg shuffled IC > avg unshuffled IC → feature is noise or adversarial)
        gated_out = []
        for feat, shuf_ics in feat_ic_per_fold.items():
            if len(shuf_ics) >= 3:
                avg_shuf_ic = float(np.mean(shuf_ics))
                # If shuffled IC is consistently higher than baseline, drop the feature
                if avg_shuf_ic > (cv_ic if cv_metrics else 0) + 0.002:
                    gated_out.append(feat)
        if gated_out:
            logger.info(f"Adaptive gating: removing {len(gated_out)} harmful features: "
                        f"{gated_out[:5]}{'...' if len(gated_out) > 5 else ''}")
            keep_after_gate = [f for f in feature_names if f not in gated_out]
            if len(keep_after_gate) >= 10:
                X = X[keep_after_gate]
                feature_names = keep_after_gate

    # ── Final model on 80/20 chronological split ─────────────────────────────
    split_idx = int(len(X) * 0.80)
    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_val = y_clipped.iloc[:split_idx], y_clipped.iloc[split_idx:]
    sw_train = sample_weights[:split_idx]

    logger.info(f"Training final model: {len(X_train)} train | {len(X_val)} val | "
                f"{len(feature_names)} features")

    model = lgb.LGBMRegressor(**model_params)
    model.fit(X_train, y_train, sample_weight=sw_train,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])

    # ── SHAP-based feature pruning (optional second pass) ───────────────────
    if shap_prune and len(feature_names) > 15:
        shap_keep, shap_dropped = _shap_prune_features(
            model, X_val, feature_names, drop_pct=0.25,
        )
        if shap_dropped > 0 and len(shap_keep) >= 10:
            logger.info(f"SHAP pruning: {shap_dropped} low-importance features dropped "
                        f"({len(shap_keep)} retained). Retraining...")
            feature_names = shap_keep
            X = X[feature_names]
            X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
            model = lgb.LGBMRegressor(**model_params)
            model.fit(X_train, y_train, sample_weight=sw_train,
                      eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])

    val_preds  = model.predict(X_val)
    train_preds = model.predict(X_train)
    ic_val, _  = spearmanr(val_preds, y_val.values)
    ic_train, _ = spearmanr(train_preds, y_train.values)
    ic_val   = float(ic_val)   if not np.isnan(ic_val)   else 0.0
    ic_train = float(ic_train) if not np.isnan(ic_train) else 0.0

    logger.info(f"Train IC={ic_train:.4f} | Val IC={ic_val:.4f}")

    # ── Prediction scaler: maps raw predicted value → 0-100 score ────────────
    # Platt scaling: logistic regression fitted on val predictions vs binary outcome
    # (positive excess return = 1). Calibrates so score ≈ empirical win probability.
    platt_scaler = None
    if len(val_preds) >= 50:
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.calibration import CalibratedClassifierCV
            val_binary = (y_val.values > 0).astype(int)
            platt_lr = LogisticRegression(C=1.0, max_iter=500)
            platt_lr.fit(val_preds.reshape(-1, 1), val_binary)
            # Calibrated probabilities from training set (for inference scaling)
            train_binary = (y_train.values > 0).astype(int)
            calib_probs = platt_lr.predict_proba(train_preds.reshape(-1, 1))[:, 1]
            platt_scaler = platt_lr
            val_calib_probs = platt_lr.predict_proba(val_preds.reshape(-1, 1))[:, 1]
            val_calib_acc = float(np.mean((val_calib_probs > 0.5) == val_binary))
            logger.info(f"Platt scaling: val calibrated acc={val_calib_acc:.3f}  "
                        f"(prob range [{val_calib_probs.min():.3f}, {val_calib_probs.max():.3f}])")
        except Exception as e:
            logger.debug(f"Platt scaling failed (non-critical): {e}")
            platt_scaler = None

    # QuantileTransformer as fallback scaler (on train predictions)
    pred_scaler = QuantileTransformer(n_quantiles=min(500, len(train_preds)),
                                      output_distribution="uniform", random_state=42)
    pred_scaler.fit(train_preds.reshape(-1, 1))

    # Feature importance (top 15)
    importance = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    logger.info("Top 15 features by importance:")
    for feat, imp_val in importance.head(15).items():
        logger.info(f"  {feat:25s}  {imp_val:.0f}")

    # SHAP importance analysis (if available)
    shap_importance = None
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_val)
        shap_importance = pd.Series(
            np.abs(shap_values).mean(axis=0), index=feature_names
        ).sort_values(ascending=False)
        logger.info("Top 15 features by SHAP importance:")
        for feat, imp_val in shap_importance.head(15).items():
            logger.info(f"  {feat:25s}  {imp_val:.6f}")
    except ImportError:
        logger.debug("shap not installed — skipping SHAP analysis")
    except Exception as e:
        logger.debug(f"SHAP analysis failed (non-critical): {e}")

    payload = {
        "model": model,
        "quantile_transformer": qt,
        "pred_scaler": pred_scaler,
        "platt_scaler": platt_scaler,
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "version": "5.0",
        "trained_date": datetime.today().strftime("%Y-%m-%d"),
        "ic_train": round(ic_train, 4),
        "ic_val": round(ic_val, 4),
        "n_train_samples": len(X_train),
        "n_val_samples": len(X_val),
        "hold_days": hold_days,
        "feature_importance": importance.head(30).to_dict(),
    }
    if shap_importance is not None:
        payload["shap_importance"] = shap_importance.to_dict()
    if cv_metrics:
        payload["cv_ic"]      = round(cv_ic, 4)
        payload["cv_ic_std"]  = round(cv_ic_std, 4)
        payload["cv_ic_sharpe"] = round(ic_sharpe, 3)
        payload["n_cv_folds"] = len(cv_metrics)
    if optuna_trials > 0:
        payload["optuna_best_params"] = dict(study.best_params)
        payload["optuna_best_ic"] = round(study.best_value, 4)
    return payload


# ── XGBoost LambdaRank alternative ───────────────────────────────────────────

def train_model_xgb(
    X: pd.DataFrame,
    y: pd.Series,           # continuous excess return (regression target)
    dates: pd.Series,
    hold_days: int = HOLD_DAYS,
    optuna_trials: int = 0,
    feature_prune: bool = True,
) -> dict:
    """Train XGBoost with rank:ndcg loss — directly optimizes ranking quality.

    Groups rows by date so ranking loss is computed within each date's universe,
    which is the correct framing for a cross-sectional stock picker.

    Falls back gracefully if xgboost is not installed.
    """
    try:
        import xgboost as xgb
        from sklearn.preprocessing import QuantileTransformer
        from sklearn.linear_model import LogisticRegression
    except ImportError as e:
        raise ImportError(f"Missing dependency: {e}. Run: pip install xgboost scikit-learn")

    feature_names = list(X.columns)

    # Sort chronologically
    sort_idx = np.argsort(dates.values)
    X = X.iloc[sort_idx].reset_index(drop=True)
    y = y.iloc[sort_idx].reset_index(drop=True)
    dates_sorted = dates.iloc[sort_idx].reset_index(drop=True)

    # Winsorise
    y_std = float(y.std())
    y_mean = float(y.mean())
    y_clipped = y.clip(y_mean - 3 * y_std, y_mean + 3 * y_std)
    logger.info(f"XGB target winsorised: [{y_mean - 3*y_std:.4f}, {y_mean + 3*y_std:.4f}]")

    # Compute group sizes for rank:ndcg (group = number of stocks per date)
    date_counts = dates_sorted.value_counts().sort_index()
    # Groups must be aligned to the sorted date order
    group_series = dates_sorted.map(date_counts)
    # XGBoost needs groups in the order they appear
    _, group_sizes = np.unique(dates_sorted.values, return_counts=True)
    group_sizes = group_sizes.tolist()

    # Quantile transform (fit on train 80% only)
    n = len(X)
    split_idx = int(n * 0.80)
    qt = QuantileTransformer(n_quantiles=min(1000, split_idx),
                             output_distribution="uniform", random_state=42)
    qt.fit(X.iloc[:split_idx])
    X_qt = pd.DataFrame(qt.transform(X), columns=feature_names)
    logger.info(f"XGB quantile transform applied (n_quantiles={qt.n_quantiles_})")

    # Convert y to relevance labels for ndcg:
    # rank:ndcg expects integer relevance [0, max_label]; map excess return to 0-4 buckets
    percentiles = np.percentile(y_clipped.values, [20, 40, 60, 80])
    relevance = np.zeros(n, dtype=np.int32)
    relevance[y_clipped.values > percentiles[3]] = 4   # top 20%
    relevance[np.logical_and(y_clipped.values > percentiles[2], y_clipped.values <= percentiles[3])] = 3
    relevance[np.logical_and(y_clipped.values > percentiles[1], y_clipped.values <= percentiles[2])] = 2
    relevance[np.logical_and(y_clipped.values > percentiles[0], y_clipped.values <= percentiles[1])] = 1

    X_train, X_val = X_qt.iloc[:split_idx], X_qt.iloc[split_idx:]
    y_rel_train = relevance[:split_idx]
    y_rel_val = relevance[split_idx:]
    y_ret_val = y_clipped.values[split_idx:]

    # Train/val group sizes (by date)
    train_dates = dates_sorted.iloc[:split_idx]
    val_dates = dates_sorted.iloc[split_idx:]
    _, train_groups = np.unique(train_dates.values, return_counts=True)
    _, val_groups = np.unique(val_dates.values, return_counts=True)

    xgb_params = dict(
        objective="rank:ndcg",
        eval_metric="ndcg@10",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
        early_stopping_rounds=30,
    )

    # Optuna HPO for XGBoost
    if optuna_trials > 0:
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)

            def _xgb_objective(trial):
                p = dict(xgb_params)
                p["max_depth"] = trial.suggest_int("max_depth", 3, 8)
                p["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.1, log=True)
                p["min_child_weight"] = trial.suggest_int("min_child_weight", 20, 200)
                p["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
                p["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.4, 1.0)
                p["reg_lambda"] = trial.suggest_float("reg_lambda", 0.1, 10.0, log=True)
                p["reg_alpha"] = trial.suggest_float("reg_alpha", 0.01, 2.0, log=True)

                m = xgb.XGBRanker(**p)
                m.fit(X_train, y_rel_train, group=train_groups,
                      eval_set=[(X_val, y_rel_val)], eval_group=[val_groups],
                      verbose=False)
                preds = m.predict(X_val)
                ic, _ = spearmanr(preds, y_ret_val)
                return float(ic) if not np.isnan(ic) else 0.0

            study = optuna.create_study(direction="maximize")
            study.optimize(_xgb_objective, n_trials=optuna_trials, show_progress_bar=False)
            logger.info(f"XGB Optuna best IC={study.best_value:.4f}: {study.best_params}")
            xgb_params.update(study.best_params)
        except Exception as e:
            logger.warning(f"XGB Optuna failed: {e}")

    model = xgb.XGBRanker(**xgb_params)
    model.fit(X_train, y_rel_train, group=train_groups,
              eval_set=[(X_val, y_rel_val)], eval_group=[val_groups],
              verbose=False)

    val_preds = model.predict(X_val)
    train_preds = model.predict(X_train)
    ic_val, _ = spearmanr(val_preds, y_ret_val)
    ic_train, _ = spearmanr(train_preds, y_clipped.values[:split_idx])
    ic_val = float(ic_val) if not np.isnan(ic_val) else 0.0
    ic_train = float(ic_train) if not np.isnan(ic_train) else 0.0
    logger.info(f"XGB Train IC={ic_train:.4f} | Val IC={ic_val:.4f}")

    # pred_scaler maps ranker scores to [0,1]
    pred_scaler = QuantileTransformer(n_quantiles=min(500, len(train_preds)),
                                      output_distribution="uniform", random_state=42)
    pred_scaler.fit(train_preds.reshape(-1, 1))

    # Platt calibration on val predictions
    platt_scaler = None
    try:
        from sklearn.linear_model import LogisticRegression
        val_binary = (y_ret_val > 0).astype(int)
        if val_binary.sum() > 10 and (len(val_binary) - val_binary.sum()) > 10:
            platt_lr = LogisticRegression(C=1.0, max_iter=500)
            platt_lr.fit(val_preds.reshape(-1, 1), val_binary)
            platt_scaler = platt_lr
            calib_acc = float(np.mean(
                (platt_lr.predict_proba(val_preds.reshape(-1, 1))[:, 1] > 0.5) == val_binary
            ))
            logger.info(f"XGB Platt scaling: val calibrated acc={calib_acc:.3f}")
    except Exception as e:
        logger.debug(f"XGB Platt failed: {e}")

    importance = pd.Series(
        model.feature_importances_, index=feature_names
    ).sort_values(ascending=False)
    logger.info("XGB Top 15 features by importance:")
    for feat, imp_val in importance.head(15).items():
        logger.info(f"  {feat:25s}  {imp_val:.4f}")

    return {
        "model": model,
        "quantile_transformer": qt,
        "pred_scaler": pred_scaler,
        "platt_scaler": platt_scaler,
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "version": "5.0-xgb",
        "model_type": "xgboost_lambdarank",
        "trained_date": datetime.today().strftime("%Y-%m-%d"),
        "ic_train": round(ic_train, 4),
        "ic_val": round(ic_val, 4),
        "n_train_samples": split_idx,
        "n_val_samples": n - split_idx,
        "hold_days": hold_days,
        "feature_importance": importance.head(30).to_dict(),
    }


# ── Multi-horizon ensemble training ──────────────────────────────────────────

def train_ensemble(
    history: dict[str, pd.DataFrame],
    spy_df: pd.DataFrame | None,
    fundamentals: dict | None,
    vix_daily: pd.DataFrame | None = None,
    analyst_data: dict[str, dict] | None = None,
    horizons: list[int] | None = None,
    dead_band: float = DEAD_BAND,
    cross_section: bool = CROSS_SECTION,
    sector_map: dict[str, str] | None = None,
    quintile_labels: bool = True,
    walk_forward: bool = True,
    quantile_transform: bool = True,
    optuna_trials: int = 0,
    feature_prune: bool = True,
    shap_prune: bool = False,
) -> dict:
    """Train one model per return horizon and bundle as an ensemble.

    Default horizons: [5, 20, 60] days — short, medium, long-term signals.
    Each horizon has a matching step_days (5d→5, 20d→10, 60d→30) to avoid
    excessive label overlap while preserving enough training samples.

    Ensemble weights at inference: 5d=0.25, 20d=0.50, 60d=0.25.

    Returns a dict with "horizons" key mapping hold_days → model payload.
    """
    if horizons is None:
        horizons = [5, 20, 60]

    step_days_map = {5: 5, 20: 10, 60: 30}

    horizons_payload: dict[int, dict] = {}
    for h in horizons:
        sep = "=" * 60
        logger.info(f"\n{sep}")
        logger.info(f"Ensemble: training {h}-day horizon model")
        logger.info(sep)
        step = step_days_map.get(h, max(1, h // 2))
        X, y, dates = build_training_dataset(
            history,
            spy_df=spy_df,
            fundamentals=fundamentals,
            vix_daily=vix_daily,
            analyst_data=analyst_data,
            hold_days=h,
            step_days=step,
            dead_band=dead_band,
            cross_section=cross_section,
            sector_map=sector_map,
            quintile_labels=quintile_labels,
        )
        payload = train_model(
            X, y, dates,
            hold_days=h,
            walk_forward=walk_forward,
            quantile_transform=quantile_transform,
            optuna_trials=optuna_trials,
            feature_prune=feature_prune,
            shap_prune=shap_prune,
        )
        horizons_payload[h] = payload

    # Dynamic ensemble weights: proportional to each horizon's CV IC (floor at 0)
    # Cap each horizon at 0.40 to prevent 60d momentum from dominating in bull markets
    # (60d-heavy models fail in volatile/crisis regimes)
    MAX_SINGLE_WEIGHT = 0.40
    raw_weights = {h: max(0.0, hp.get("cv_ic", 0.0)) for h, hp in horizons_payload.items()}
    total_w = sum(raw_weights.values())
    if total_w > 0:
        ensemble_weights = {h: round(w / total_w, 3) for h, w in raw_weights.items()}
        # Apply cap and redistribute excess
        for _ in range(10):
            capped = {h: min(w, MAX_SINGLE_WEIGHT) for h, w in ensemble_weights.items()}
            excess = sum(ensemble_weights[h] - capped[h] for h in ensemble_weights)
            if excess < 1e-6:
                ensemble_weights = capped
                break
            uncapped = {h for h in capped if capped[h] < MAX_SINGLE_WEIGHT}
            if not uncapped:
                ensemble_weights = capped
                break
            total_uncapped = sum(capped[h] for h in uncapped)
            if total_uncapped <= 0:
                per = excess / len(uncapped)
                for h in uncapped:
                    capped[h] = round(capped[h] + per, 3)
            else:
                for h in uncapped:
                    capped[h] = round(capped[h] + excess * (capped[h] / total_uncapped), 3)
            ensemble_weights = capped
    else:
        ensemble_weights = {h: round(1 / len(horizons_payload), 3) for h in horizons_payload}

    logger.info("\nEnsemble summary:")
    for h, hp in horizons_payload.items():
        cv_str = f"  CPCV_IC={hp.get('cv_ic', 0):.4f}±{hp.get('cv_ic_std', 0):.4f}" if "cv_ic" in hp else ""
        logger.info(f"  {h:2d}d: val_IC={hp.get('ic_val', 0):.4f}{cv_str}  "
                    f"weight={ensemble_weights.get(h, 0):.3f}")

    # Regime-adaptive weights: heuristic defaults based on horizon analysis.
    # These are loaded by predictor.py and interpolated via VIX-sigmoid.
    # Can be overridden by running backtest_ml.py optimize_regime_weights() on results.
    horizon_list = sorted(horizons_payload.keys())
    regime_weights = {
        "crisis": {horizon_list[0]: 0.55, horizon_list[1]: 0.30, horizon_list[2]: 0.15},
        "elevated": {horizon_list[0]: 0.45, horizon_list[1]: 0.35, horizon_list[2]: 0.20},
        "normal": dict(ensemble_weights),
        "low_vol": {horizon_list[0]: 0.15, horizon_list[1]: 0.35, horizon_list[2]: 0.50},
    }
    logger.info(f"  Regime weights: {regime_weights}")

    return {
        "horizons": horizons_payload,
        "ensemble_weights": ensemble_weights,
        "regime_weights": regime_weights,
        "version": "5.0",
        "trained_date": datetime.today().strftime("%Y-%m-%d"),
        "universe_size": len(history),
    }


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train LightGBM ML model for NasdaqMillionaire")
    parser.add_argument(
        "--symbols", nargs="+", default=None,
        help="Custom list of symbols (default: auto-fetch S&P 500)",
    )
    parser.add_argument(
        "--max-symbols", type=int, default=None,
        help="Limit universe size (useful for a quick test run)",
    )
    parser.add_argument(
        "--output-path", type=str, default=None,
        help=f"Output path for model pickle (default: {MODEL_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--years", type=float, default=LOOKBACK_YEARS,
        help=f"Years of history to download (default: {LOOKBACK_YEARS})",
    )
    parser.add_argument(
        "--hold-days", type=int, default=HOLD_DAYS,
        help=f"Forward return horizon in trading days (default: {HOLD_DAYS})",
    )
    parser.add_argument(
        "--step-days", type=int, default=STEP_DAYS,
        help=f"Sample every N bars to reduce label autocorrelation (default: {STEP_DAYS})",
    )
    parser.add_argument(
        "--dead-band", type=float, default=DEAD_BAND,
        help=f"Skip samples where |forward_return| < this (default: {DEAD_BAND}). "
             "Set 0 to disable.",
    )
    parser.add_argument(
        "--no-cross-section", action="store_true",
        help="Use raw up/down labels instead of market-neutral cross-sectional labels",
    )
    parser.add_argument(
        "--no-walk-forward", action="store_true",
        help="Skip walk-forward cross-validation (faster, less diagnostic info)",
    )
    parser.add_argument(
        "--no-quantile", action="store_true",
        help="Disable quantile feature normalization (not recommended)",
    )
    parser.add_argument(
        "--no-fundamentals", action="store_true",
        help="Skip fundamental data download (faster, but loses FUND_* features)",
    )
    parser.add_argument(
        "--optuna", type=int, default=0, metavar="N",
        help="Run N Optuna hyperparameter optimization trials (0 = skip, recommended: 50)",
    )
    parser.add_argument(
        "--no-prune", action="store_true",
        help="Skip feature pruning (keep all features regardless of importance)",
    )
    parser.add_argument(
        "--multi-horizon", action="store_true",
        help="Train 5d/20d/60d ensemble model (saves to lgbm_ensemble.pkl by default)",
    )
    parser.add_argument(
        "--no-quintile", action="store_true",
        help="Use median-split labels instead of top/bottom quintile (quintile=True by default)",
    )
    parser.add_argument(
        "--no-sector", action="store_true",
        help="Disable sector-aware cross-sectional comparison (uses market-wide median)",
    )
    parser.add_argument(
        "--xgb", action="store_true",
        help="Train XGBoost LambdaRank (rank:ndcg) instead of LightGBM Huber regressor",
    )
    parser.add_argument(
        "--shap-prune", action="store_true",
        help="Enable SHAP-based feature pruning (drops bottom 25%% features by |SHAP|, retrains)",
    )
    args = parser.parse_args()

    if args.output_path:
        output_path = Path(args.output_path)
    elif args.multi_horizon:
        output_path = ENSEMBLE_OUTPUT_PATH
    else:
        output_path = MODEL_OUTPUT_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sector_map = None if args.no_sector else SECTOR_MAP
    quintile_labels = not args.no_quintile

    # ── 1. Universe ────────────────────────────────────────────────────────────
    if args.symbols:
        symbols = args.symbols
        logger.info(f"Using {len(symbols)} user-provided symbols")
    else:
        symbols = _get_sp500_symbols()

    if args.max_symbols:
        symbols = symbols[: args.max_symbols]
        logger.info(f"Universe capped at {len(symbols)} symbols")

    # ── 2. Download ────────────────────────────────────────────────────────────
    history = download_history(symbols, years=args.years)
    if not history:
        logger.error("No history downloaded — aborting")
        sys.exit(1)

    # Download SPY separately for market regime context (avoids batch-download failures)
    spy_df: pd.DataFrame | None = None
    try:
        import yfinance as yf
        end = datetime.today()
        start = end - timedelta(days=int(args.years * 365.25))
        _raw = yf.download("SPY", start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                           auto_adjust=True, progress=False)
        if not _raw.empty and len(_raw.dropna()) >= 200:
            spy_df = _raw.dropna()
            logger.info(f"SPY context loaded: {len(spy_df)} bars")
        else:
            logger.warning("SPY download returned insufficient data — MKT_* features will be 0.0")
    except Exception as e:
        logger.warning(f"SPY download failed — MKT_* features will be 0.0: {e}")

    # ── 3. Download fundamentals ──────────────────────────────────────────────
    fundamentals: dict | None = None
    if not args.no_fundamentals:
        fundamentals = download_fundamentals(list(history.keys()), years=max(8, int(args.years) + 1))

    # ── 3b. Download VIX history ─────────────────────────────────────────────
    vix_daily: pd.DataFrame | None = None
    try:
        vix_daily = precompute_vix_daily(years=max(8, int(args.years) + 1))
        if vix_daily is not None:
            logger.info(f"VIX history loaded: {len(vix_daily)} bars")
        else:
            logger.warning("VIX history unavailable — MACRO_VIX features will be 0.0")
    except Exception as e:
        logger.warning(f"VIX download failed: {e}")

    # ── 3c. Download analyst intelligence ────────────────────────────────────
    analyst_data: dict[str, dict] | None = None
    if not args.no_fundamentals:  # analyst is bundled with fundamentals flag
        analyst_data = download_analyst_snapshot(list(history.keys()))

    # ── 4. Build dataset & train ──────────────────────────────────────────────
    common_kwargs = dict(
        spy_df=spy_df,
        fundamentals=fundamentals,
        vix_daily=vix_daily,
        analyst_data=analyst_data,
        dead_band=args.dead_band,
        cross_section=not args.no_cross_section,
        sector_map=sector_map,
        quintile_labels=quintile_labels,
    )
    train_kwargs = dict(
        walk_forward=not args.no_walk_forward,
        quantile_transform=not args.no_quantile,
        optuna_trials=args.optuna,
        feature_prune=not args.no_prune,
        shap_prune=args.shap_prune,
    )

    if args.multi_horizon:
        logger.info("Training multi-horizon ensemble (5d / 20d / 60d)…")
        payload = train_ensemble(
            history,
            **common_kwargs,
            **train_kwargs,
        )
    else:
        logger.info("Building training dataset (this may take a few minutes)…")
        X, y, dates = build_training_dataset(
            history,
            hold_days=args.hold_days,
            step_days=args.step_days,
            **common_kwargs,
        )
        if getattr(args, "xgb", False):
            logger.info("Training XGBoost LambdaRank model (rank:ndcg)…")
            payload = train_model_xgb(
                X, y, dates,
                hold_days=args.hold_days,
                optuna_trials=args.optuna,
                feature_prune=not args.no_prune,
            )
        else:
            logger.info("Training LightGBM model…")
            payload = train_model(
                X, y, dates,
                hold_days=args.hold_days,
                **train_kwargs,
            )
        payload["universe_size"] = len(history)

    # ── 5. Save ───────────────────────────────────────────────────────────────
    with open(output_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info(f"Model saved to {output_path}")

    if args.multi_horizon:
        logger.info("Done — ensemble model. Run the pipeline with --stock AAPL to verify.")
    else:
        cv_str = ""
        if "cv_ic" in payload:
            cv_str = (f"  CPCV_IC={payload['cv_ic']:.4f}±{payload.get('cv_ic_std',0):.4f}"
                      f"  IC-Sharpe={payload.get('cv_ic_sharpe',0):.2f}")
        logger.info(
            f"Summary: val_IC={payload['ic_val']:.4f}  train_IC={payload['ic_train']:.4f}"
            f"{cv_str}  trained_on={payload['trained_date']}"
        )
        logger.info("Done. Run the pipeline with --stock AAPL to verify ML score integration.")


if __name__ == "__main__":
    main()
