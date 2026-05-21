#!/usr/bin/env python3
"""Walk-forward quant threshold calibration.

Sweeps buy_threshold and sell_threshold over the existing BacktestEngine,
measuring IC (Spearman rank correlation of score vs. forward return) for
each combination.  Reports the Pareto-optimal (IC, signal_count) frontier
and recommends the threshold pair with the best IC above a minimum signal
count.

Usage:
    python scripts/calibrate_thresholds.py --symbols AAPL MSFT NVDA GOOGL AMZN
    python scripts/calibrate_thresholds.py --symbols AAPL MSFT --buy-grid 55 60 65 70 --sell-grid 30 35 40 45
    python scripts/calibrate_thresholds.py --watchlist  # uses config watchlist

Outputs:
    - Console table sorted by IC descending
    - out/calibration/thresholds_YYYYMMDD_HHMMSS.csv
"""

import argparse
import csv
import logging
import sys
import warnings
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.backtest import BacktestEngine

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULT_BUY_GRID = [55.0, 60.0, 62.5, 65.0, 67.5, 70.0]
DEFAULT_SELL_GRID = [30.0, 32.5, 35.0, 37.5, 40.0, 45.0]
MIN_SIGNALS = 30           # Minimum signal count to consider a result reliable
OUTPUT_DIR = "out/calibration"

FALLBACK_SYMBOLS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO",
    "BRK-B", "JPM", "UNH", "LLY", "V", "XOM", "MA", "JNJ", "PG",
    "HD", "MRK", "CVX",
]


# ── Core sweep ────────────────────────────────────────────────────────────────

def _run_sweep(
    symbols: list[str],
    buy_grid: list[float],
    sell_grid: list[float],
    lookback_years: float,
    hold_days: int,
) -> list[dict]:
    """Download history once, then sweep all threshold combinations."""

    # Download OHLCV history once (shared across all threshold combinations)
    print(f"Downloading history for {len(symbols)} symbols (lookback={lookback_years}y, hold={hold_days}d)…")
    base_engine = BacktestEngine({
        "backtest": {
            "lookback_years": lookback_years,
            "hold_days": hold_days,
            "buy_threshold": 60.0,   # placeholder, overridden per iteration
            "sell_threshold": 40.0,
            "step_days": 5,
        }
    })
    history = base_engine._download(symbols)
    if not history:
        print("ERROR: No history downloaded — check symbols and network.")
        sys.exit(1)

    total_combos = len(buy_grid) * len(sell_grid)
    print(f"Sweeping {len(buy_grid)} buy × {len(sell_grid)} sell = {total_combos} threshold combos…\n")

    results = []
    valid_combos = [(b, s) for b, s in product(buy_grid, sell_grid) if b > s + 5]

    for idx, (buy_thr, sell_thr) in enumerate(valid_combos, 1):
        engine = BacktestEngine({
            "backtest": {
                "lookback_years": lookback_years,
                "hold_days": hold_days,
                "buy_threshold": buy_thr,
                "sell_threshold": sell_thr,
                "step_days": 5,
                "results_dir": "out/calibration/_tmp",
            }
        })
        # Inject pre-downloaded history to avoid redundant network calls
        engine._cached_history = history

        all_signals = []
        for sym, df in history.items():
            sigs = engine._compute_signals_for_symbol(sym, df)
            all_signals.extend(sigs)

        n_signals = len(all_signals)
        n_buy = sum(1 for s in all_signals if s.signal == "BUY")
        n_sell = sum(1 for s in all_signals if s.signal == "SELL")

        # IC: Spearman rank correlation between quant_score and forward_return
        ic: Optional[float] = None
        if n_signals >= MIN_SIGNALS:
            scores = np.array([s.quant_score for s in all_signals])
            fwd_rets = np.array([s.forward_return_20d or 0.0 for s in all_signals])
            from scipy.stats import spearmanr
            ic_val, ic_pval = spearmanr(scores, fwd_rets)
            if not np.isnan(ic_val):
                ic = round(float(ic_val), 5)

        # Buy-only accuracy and avg return
        buy_correct = sum(1 for s in all_signals if s.signal == "BUY" and s.correct)
        buy_acc = round(buy_correct / n_buy * 100, 2) if n_buy else None
        buy_returns = [s.forward_return_20d for s in all_signals if s.signal == "BUY" and s.forward_return_20d is not None]
        avg_buy_ret = round(float(np.mean(buy_returns)) - 10 / 10_000, 4) if buy_returns else None

        row = {
            "buy_threshold": buy_thr,
            "sell_threshold": sell_thr,
            "n_signals": n_signals,
            "n_buy": n_buy,
            "n_sell": n_sell,
            "ic": ic,
            "buy_accuracy_pct": buy_acc,
            "avg_buy_return_pct": avg_buy_ret,
            "reliable": n_signals >= MIN_SIGNALS,
        }
        results.append(row)

        status = f"IC={ic:+.4f}" if ic is not None else "IC=N/A (too few signals)"
        print(f"  [{idx:>3}/{len(valid_combos)}] BUY≥{buy_thr:.1f} SELL≤{sell_thr:.1f} → "
              f"n={n_signals:>5} {status}")

    return results


# ── Reporting ─────────────────────────────────────────────────────────────────

def _print_table(results: list[dict], top_n: int = 20) -> None:
    reliable = [r for r in results if r["reliable"] and r["ic"] is not None]
    reliable.sort(key=lambda r: -(r["ic"] or 0))

    sep = "=" * 90
    print(f"\n{sep}")
    print("THRESHOLD CALIBRATION RESULTS  (sorted by IC, reliable only)")
    print(sep)
    print(f"{'BUY≥':>6} {'SELL≤':>6} {'Signals':>8} {'n_buy':>6} {'IC':>8} "
          f"{'BuyAcc%':>8} {'BuyRet%':>8}")
    print("-" * 90)

    for r in reliable[:top_n]:
        ic_str = f"{r['ic']:+.4f}" if r["ic"] is not None else "  N/A  "
        buy_acc = f"{r['buy_accuracy_pct']:.1f}%" if r["buy_accuracy_pct"] is not None else "  N/A"
        avg_ret = f"{r['avg_buy_return_pct']:+.3f}" if r["avg_buy_return_pct"] is not None else "  N/A"
        print(f"{r['buy_threshold']:>6.1f} {r['sell_threshold']:>6.1f} "
              f"{r['n_signals']:>8} {r['n_buy']:>6} "
              f"{ic_str:>8} {buy_acc:>8} {avg_ret:>8}")

    if reliable:
        best = reliable[0]
        print(f"\n{'─'*90}")
        print(f"Recommended: BUY≥{best['buy_threshold']:.1f}  SELL≤{best['sell_threshold']:.1f}"
              f"  (IC={best['ic']:+.4f}, n={best['n_signals']})")
        print(f"{'─'*90}")
    print(f"{sep}\n")


def _save_csv(results: list[dict]) -> None:
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.today().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"thresholds_{ts}.csv"
    if not results:
        return
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved to {csv_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", nargs="+", metavar="SYM",
                   help="Ticker symbols to use (default: 20-stock fallback universe)")
    p.add_argument("--watchlist", action="store_true",
                   help="Load symbols from config/settings.yaml watchlist instead")
    p.add_argument("--buy-grid", nargs="+", type=float, dest="buy_grid",
                   default=DEFAULT_BUY_GRID, metavar="THR",
                   help="Buy threshold values to sweep (default: 55 60 62.5 65 67.5 70)")
    p.add_argument("--sell-grid", nargs="+", type=float, dest="sell_grid",
                   default=DEFAULT_SELL_GRID, metavar="THR",
                   help="Sell threshold values to sweep (default: 30 32.5 35 37.5 40 45)")
    p.add_argument("--lookback-years", type=float, default=3.0, dest="lookback_years",
                   help="Years of history to use (default: 3)")
    p.add_argument("--hold-days", type=int, default=20, dest="hold_days",
                   help="Forward-return holding period in days (default: 20)")
    p.add_argument("--top-n", type=int, default=20, dest="top_n",
                   help="Number of rows to display in the results table (default: 20)")
    p.add_argument("--no-csv", action="store_true", dest="no_csv",
                   help="Skip saving results to CSV")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.watchlist:
        try:
            import yaml
            cfg_path = PROJECT_ROOT / "config" / "settings.yaml"
            with cfg_path.open() as f:
                cfg = yaml.safe_load(f)
            symbols = cfg.get("watchlist", FALLBACK_SYMBOLS)
            print(f"Loaded {len(symbols)} symbols from watchlist.")
        except Exception as e:
            print(f"Warning: could not load watchlist ({e}), using fallback universe.")
            symbols = FALLBACK_SYMBOLS
    elif args.symbols:
        symbols = [s.upper() for s in args.symbols]
    else:
        symbols = FALLBACK_SYMBOLS
        print(f"Using fallback universe ({len(symbols)} symbols).")

    results = _run_sweep(
        symbols=symbols,
        buy_grid=sorted(set(args.buy_grid)),
        sell_grid=sorted(set(args.sell_grid)),
        lookback_years=args.lookback_years,
        hold_days=args.hold_days,
    )

    _print_table(results, top_n=args.top_n)

    if not args.no_csv:
        _save_csv(results)


if __name__ == "__main__":
    main()
