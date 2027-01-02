"""Walk-Forward Validation Engine.

Tests whether the quant-scoring strategy is robust out-of-sample by rolling a
train window → calibrate thresholds → test on the next window → advance.

This prevents the common mistake of reporting backtest metrics on the same data
used to calibrate entry/exit thresholds.

Usage:
    python scripts/walk_forward.py --symbols AAPL MSFT NVDA GOOGL AMZN
    python scripts/walk_forward.py           # uses config watchlist
    python scripts/walk_forward.py --train-months 24 --test-months 6 --step-months 3
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── Bootstrap project path ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("walk_forward")

DEFAULT_TRAIN_MONTHS = 24
DEFAULT_TEST_MONTHS = 6
DEFAULT_STEP_MONTHS = 3
# Grid aligned with live strategy signal thresholds (buy_quant: 55, sell_quant: 40)
DEFAULT_BUY_GRID = [52.5, 55.0, 57.5, 60.0, 62.5, 65.0]
DEFAULT_SELL_GRID = [35.0, 37.5, 40.0, 42.5, 45.0]
MIN_SIGNALS_THRESHOLD = 10  # Fold with fewer signals is skipped


@dataclass
class FoldResult:
    """Result for one walk-forward fold."""
    fold_idx: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    optimal_buy_threshold: float
    optimal_sell_threshold: float
    train_accuracy_pct: Optional[float]
    oos_accuracy_pct: Optional[float]
    oos_sharpe: Optional[float]
    oos_ic: Optional[float]
    oos_n_signals: int
    oos_avg_return_pct: Optional[float]
    note: str = ""


@dataclass
class WalkForwardResult:
    """Aggregate walk-forward result across all folds."""
    folds: list[FoldResult] = field(default_factory=list)
    mean_oos_accuracy: Optional[float] = None
    mean_oos_sharpe: Optional[float] = None
    mean_oos_ic: Optional[float] = None
    stability_score: Optional[float] = None   # 0-1; higher = more stable across folds
    threshold_stability: Optional[float] = None  # std of optimal thresholds
    summary: str = ""


def _format_metric(value: Optional[float]) -> str:
    return "N/A" if value is None else str(value)


def _date_add_months(dt: datetime, months: int) -> datetime:
    month = dt.month - 1 + months
    year = dt.year + month // 12
    month = month % 12 + 1
    import calendar
    day = min(dt.day, calendar.monthrange(year, month)[1])
    return dt.replace(year=year, month=month, day=day)


def _download_history(symbols: list[str], lookback_years: float = 5.0) -> dict[str, pd.DataFrame]:
    """Download OHLCV history with parquet cache and per-symbol individual fallback."""
    import hashlib
    from src.data.backtest import _download_ohlcv_robust

    cache_dir = PROJECT_ROOT / "data" / "cache" / "ohlcv"
    cache_dir.mkdir(parents=True, exist_ok=True)

    end = datetime.today()
    start = end - timedelta(days=int(lookback_years * 365.25) + 60)
    cache_key = hashlib.md5(
        f"{sorted(symbols)}_{start.date()}_{end.date()}".encode()
    ).hexdigest()[:12]
    cache_path = cache_dir / f"wf_{cache_key}.parquet"

    if cache_path.exists():
        logger.info(f"Cache hit: {cache_path.name}")
        try:
            combined = pd.read_parquet(cache_path)
            return {
                sym: combined.xs(sym, level="symbol").sort_index()
                for sym in combined.index.get_level_values("symbol").unique()
            }
        except Exception as e:
            logger.warning(f"Cache read failed ({e}), re-downloading")

    logger.info(f"Downloading {len(symbols)} symbols ({start.date()} → {end.date()})…")
    history = _download_ohlcv_robust(
        symbols,
        start_str=start.strftime("%Y-%m-%d"),
        end_str=end.strftime("%Y-%m-%d"),
        min_bars=200,
    )
    logger.info(f"Downloaded {len(history)}/{len(symbols)} symbols")

    # Persist to parquet
    if history:
        try:
            frames = [df.assign(symbol=sym).set_index("symbol", append=True) for sym, df in history.items()]
            pd.concat(frames).to_parquet(cache_path)
            logger.info(f"Saved to cache: {cache_path.name}")
        except Exception as e:
            logger.warning(f"Cache write failed: {e}")

    return history


def _compute_signals_in_window(
    sym: str,
    df: pd.DataFrame,
    buy_threshold: float,
    sell_threshold: float,
    hold_days: int = 20,
    step_days: int = 5,
    min_date: Optional[datetime] = None,
) -> list[dict]:
    """Compute quant signals for a single symbol within the given df slice.

    ``min_date`` — when provided, only signals on or after this date are
    collected.  Pass the full history slice (including warmup bars before the
    OOS window) so that ``compute_indicators`` has enough data, but restrict
    which signals are returned to the OOS period.
    """
    from src.data.technical import TechnicalDataFetcher
    from src.data.quant_score import compute_quant_scores
    from src.data.models import PriceData, FundamentalData

    fetcher = TechnicalDataFetcher()
    MIN_BARS = 120

    closes = df["Close"].values
    dates = df.index.tolist()
    signals = []

    start_idx = MIN_BARS
    end_idx = len(df) - hold_days - 1

    for idx in range(start_idx, end_idx, step_days):
        try:
            # Skip bars that fall before the OOS window when warmup data is included
            if min_date is not None:
                bar_date = dates[idx]
                if hasattr(bar_date, "to_pydatetime"):
                    bar_date = bar_date.to_pydatetime().replace(tzinfo=None)
                elif hasattr(bar_date, "tzinfo") and bar_date.tzinfo is not None:
                    bar_date = bar_date.replace(tzinfo=None)
                if bar_date < min_date.replace(tzinfo=None):
                    continue

            technicals = fetcher.compute_indicators(sym, df.iloc[:idx + 1])
            cp = float(closes[idx])
            prev = float(closes[idx - 1]) if idx > 0 else cp
            chg_pct = (cp - prev) / prev * 100 if prev > 0 else 0.0
            hi52 = float(np.max(closes[max(0, idx - 252):idx + 1]))
            lo52 = float(np.min(closes[max(0, idx - 252):idx + 1]))
            avg_vol = float(df["Volume"].iloc[max(0, idx - 20):idx + 1].mean())

            price_data = PriceData(
                symbol=sym,
                current_price=round(cp, 4),
                previous_close=round(prev, 4),
                change_pct=round(chg_pct, 4),
                high_52w=round(hi52, 4),
                low_52w=round(lo52, 4),
                volume=int(df["Volume"].iloc[idx]),
                avg_volume=int(avg_vol),
                history_csv="",
            )
            fund_data = FundamentalData(symbol=sym)
            qs = compute_quant_scores(price_data, technicals, fund_data)
            score = qs.technical_composite

            if score >= buy_threshold:
                sig = "BUY"
            elif score <= sell_threshold:
                sig = "SELL"
            else:
                continue

            future_close = float(closes[idx + hold_days])
            fwd_return = (future_close - cp) / cp * 100
            correct = (sig == "BUY" and fwd_return > 0) or (sig == "SELL" and fwd_return < 0)
            date_str = dates[idx].strftime("%Y-%m-%d") if hasattr(dates[idx], "strftime") else str(dates[idx])[:10]
            signals.append({
                "date": date_str, "symbol": sym, "signal": sig,
                "quant_score": round(score, 2), "fwd_return": round(fwd_return, 4),
                "correct": correct,
            })
        except Exception:
            pass

    return signals


def _evaluate_signals(signals: list[dict], hold_days: int = 20) -> dict:
    """Compute accuracy, Sharpe, and IC for a list of signal dicts."""
    if not signals:
        return {}
    correct = sum(1 for s in signals if s["correct"])
    accuracy = correct / len(signals) * 100
    returns = [s["fwd_return"] for s in signals]
    buy_rets = [s["fwd_return"] for s in signals if s["signal"] == "BUY"]
    sharpe = None
    if len(buy_rets) >= 4:
        arr = np.array(buy_rets)
        if arr.std() > 0:
            sharpe = round(float(arr.mean() / arr.std() * (252 / hold_days) ** 0.5), 3)
    ic = None
    if len(signals) >= 8:
        scores_arr = [s["quant_score"] for s in signals]
        rets_arr = [s["fwd_return"] for s in signals]
        ic_val, _ = spearmanr(scores_arr, rets_arr)
        if not np.isnan(ic_val):
            ic = round(float(ic_val), 4)
    return {
        "accuracy_pct": round(accuracy, 2),
        "avg_return_pct": round(float(np.mean(returns)), 4) if returns else None,
        "sharpe": sharpe,
        "ic": ic,
        "n_signals": len(signals),
    }


def _calibrate_thresholds(
    sym_slices: dict[str, pd.DataFrame],
    buy_grid: list[float],
    sell_grid: list[float],
    hold_days: int = 20,
) -> tuple[float, float]:
    """Grid-search optimal buy/sell thresholds on the training window.

    Optimises the **Sharpe ratio** of BUY-signal forward returns rather than
    raw accuracy (% correct).  Accuracy ignores return magnitude — a strategy
    with 60% accuracy but losses 3× larger than gains is catastrophic.  Sharpe
    rewards both return level AND consistency, making it far more robust as a
    calibration target.

    Falls back to accuracy if no grid configuration yields ≥4 BUY signals.
    """
    best: dict = {"sharpe": -np.inf, "accuracy": 0.0, "buy_t": 55.0, "sell_t": 40.0}
    for buy_t in buy_grid:
        for sell_t in sell_grid:
            if sell_t >= buy_t:
                continue
            all_sigs: list[dict] = []
            for sym, df in sym_slices.items():
                all_sigs.extend(_compute_signals_in_window(sym, df, buy_t, sell_t, hold_days))
            if len(all_sigs) < MIN_SIGNALS_THRESHOLD:
                continue
            metrics = _evaluate_signals(all_sigs, hold_days)
            sharpe = metrics.get("sharpe")
            accuracy = metrics.get("accuracy_pct", 0.0)
            # Primary: Sharpe; secondary tiebreak: accuracy
            if sharpe is not None and sharpe > best["sharpe"]:
                best = {"sharpe": sharpe, "accuracy": accuracy, "buy_t": buy_t, "sell_t": sell_t}
            elif sharpe is None and accuracy > best["accuracy"] and best["sharpe"] == -np.inf:
                best = {"sharpe": -np.inf, "accuracy": accuracy, "buy_t": buy_t, "sell_t": sell_t}
    return best["buy_t"], best["sell_t"]


class WalkForwardEngine:
    """Rolling walk-forward validation for the quant scoring strategy."""

    def __init__(
        self,
        train_months: int = DEFAULT_TRAIN_MONTHS,
        test_months: int = DEFAULT_TEST_MONTHS,
        step_months: int = DEFAULT_STEP_MONTHS,
        hold_days: int = 20,
        buy_grid: Optional[list[float]] = None,
        sell_grid: Optional[list[float]] = None,
    ):
        self.train_months = train_months
        self.test_months = test_months
        self.step_months = step_months
        self.hold_days = hold_days
        self.buy_grid = buy_grid or DEFAULT_BUY_GRID
        self.sell_grid = sell_grid or DEFAULT_SELL_GRID

    def run(self, symbols: list[str]) -> WalkForwardResult:
        """Execute walk-forward analysis for the given symbols."""
        logger.info(
            "Heuristic backtest: train=%dmo test=%dmo step=%dmo hold=%d trading days",
            self.train_months, self.test_months, self.step_months, self.hold_days,
        )
        # Lookback = train + test + a full extra train window for warm-up
        lookback_years = (self.train_months + self.test_months * 3) / 12.0 + 1.0
        history = _download_history(symbols, lookback_years=lookback_years)
        if not history:
            logger.error("No usable history downloaded")
            return WalkForwardResult(summary="FAILED — no history downloaded")

        all_dates = sorted(set().union(*(df.index for df in history.values())))
        if len(all_dates) < 300:
            return WalkForwardResult(summary=f"FAILED — insufficient history ({len(all_dates)} bars)")

        start_dt = all_dates[0]
        end_dt = all_dates[-1]
        folds: list[FoldResult] = []
        fold_idx = 0

        fold_start = start_dt
        while True:
            train_end = _date_add_months(fold_start, self.train_months)
            test_end = _date_add_months(train_end, self.test_months)
            if test_end > end_dt:
                break

            # Slice data for this fold
            train_slices = {
                sym: df[fold_start:train_end]
                for sym, df in history.items()
                if len(df[fold_start:train_end]) >= 120
            }
            # OOS slices include warmup bars from the training period so that
            # compute_indicators() has ≥120 bars even at the start of the test window.
            test_slices = {
                sym: df[fold_start:test_end]
                for sym, df in history.items()
                if len(df[train_end:test_end]) >= 30
            }

            train_start_str = fold_start.strftime("%Y-%m-%d")
            train_end_str = train_end.strftime("%Y-%m-%d")
            test_start_str = train_end.strftime("%Y-%m-%d")
            test_end_str = test_end.strftime("%Y-%m-%d")

            logger.info(
                f"Fold {fold_idx+1}: train {train_start_str}→{train_end_str} "
                f"({len(train_slices)} syms), test {test_start_str}→{test_end_str}"
            )

            if not train_slices or not test_slices:
                fold_idx += 1
                fold_start = _date_add_months(fold_start, self.step_months)
                continue

            # Calibrate on train window
            opt_buy, opt_sell = _calibrate_thresholds(
                train_slices, self.buy_grid, self.sell_grid, self.hold_days,
            )

            # Evaluate in-sample accuracy
            train_sigs: list[dict] = []
            for sym, df in train_slices.items():
                train_sigs.extend(_compute_signals_in_window(sym, df, opt_buy, opt_sell, self.hold_days))
            train_metrics = _evaluate_signals(train_sigs, self.hold_days)

            # Evaluate out-of-sample (min_date gates signals to the OOS window only)
            test_sigs: list[dict] = []
            for sym, df in test_slices.items():
                test_sigs.extend(_compute_signals_in_window(
                    sym, df, opt_buy, opt_sell, self.hold_days, min_date=train_end,
                ))
            oos_metrics = _evaluate_signals(test_sigs, self.hold_days)

            note = ""
            if len(test_sigs) < MIN_SIGNALS_THRESHOLD:
                note = f"Warning: only {len(test_sigs)} OOS signals — low statistical power"

            folds.append(FoldResult(
                fold_idx=fold_idx + 1,
                train_start=train_start_str,
                train_end=train_end_str,
                test_start=test_start_str,
                test_end=test_end_str,
                optimal_buy_threshold=opt_buy,
                optimal_sell_threshold=opt_sell,
                train_accuracy_pct=train_metrics.get("accuracy_pct"),
                oos_accuracy_pct=oos_metrics.get("accuracy_pct"),
                oos_sharpe=oos_metrics.get("sharpe"),
                oos_ic=oos_metrics.get("ic"),
                oos_n_signals=oos_metrics.get("n_signals", 0),
                oos_avg_return_pct=oos_metrics.get("avg_return_pct"),
                note=note,
            ))

            fold_idx += 1
            fold_start = _date_add_months(fold_start, self.step_months)

        result = self._aggregate(folds)
        self._print_report(result)
        return result

    def _aggregate(self, folds: list[FoldResult]) -> WalkForwardResult:
        valid = [f for f in folds if f.oos_accuracy_pct is not None and f.oos_n_signals >= MIN_SIGNALS_THRESHOLD]
        if not valid:
            return WalkForwardResult(folds=folds, summary="No folds with sufficient OOS signals")

        accuracies = [f.oos_accuracy_pct for f in valid]
        sharpes = [f.oos_sharpe for f in valid if f.oos_sharpe is not None]
        ics = [f.oos_ic for f in valid if f.oos_ic is not None]
        buy_thrs = [f.optimal_buy_threshold for f in valid]

        mean_acc = round(float(np.mean(accuracies)), 2)
        mean_sharpe = round(float(np.mean(sharpes)), 3) if sharpes else None
        mean_ic = round(float(np.mean(ics)), 4) if ics else None

        # Stability: 1 - (std_accuracy / mean_accuracy) — higher is more stable
        stability = None
        if mean_acc > 0 and len(accuracies) > 1:
            stability = round(max(0.0, 1.0 - np.std(accuracies) / mean_acc), 3)

        threshold_stab = round(float(np.std(buy_thrs)), 2) if len(buy_thrs) > 1 else 0.0

        overfitting_ratio = None
        is_folds = [f for f in folds if f.train_accuracy_pct is not None and f.oos_accuracy_pct is not None]
        if is_folds:
            avg_is = np.mean([f.train_accuracy_pct for f in is_folds])
            avg_oos = np.mean([f.oos_accuracy_pct for f in is_folds])
            overfitting_ratio = round(float(avg_oos / avg_is), 3) if avg_is > 0 else None

        summary_lines = [
            f"Walk-Forward: {len(valid)} valid folds | "
            f"Avg OOS Accuracy={mean_acc:.1f}% | "
            f"Sharpe={_format_metric(mean_sharpe)} | "
            f"IC={_format_metric(mean_ic)} | "
            f"Stability={_format_metric(stability)} | "
            f"OOS/IS ratio={_format_metric(overfitting_ratio)}",
        ]
        if overfitting_ratio is not None and overfitting_ratio < 0.85:
            summary_lines.append(
                "⚠ OOS/IS < 0.85 — signs of overfitting. Widen threshold grid or reduce feature set."
            )

        return WalkForwardResult(
            folds=folds,
            mean_oos_accuracy=mean_acc,
            mean_oos_sharpe=mean_sharpe,
            mean_oos_ic=mean_ic,
            stability_score=stability,
            threshold_stability=threshold_stab,
            summary="\n".join(summary_lines),
        )

    @staticmethod
    def _print_report(result: WalkForwardResult) -> None:
        sep = "=" * 70
        print(f"\n{sep}")
        print("WALK-FORWARD VALIDATION REPORT")
        print(sep)
        for f in result.folds:
            status = (
                f"OOS: {f.oos_accuracy_pct:.1f}%  Sharpe={_format_metric(f.oos_sharpe)}  "
                f"IC={_format_metric(f.oos_ic)}  n={f.oos_n_signals}"
                if f.oos_accuracy_pct is not None else "SKIPPED (insufficient data)"
            )
            print(
                f"Fold {f.fold_idx}: [{f.test_start}→{f.test_end}] "
                f"buy_t={f.optimal_buy_threshold} sell_t={f.optimal_sell_threshold} | {status}"
            )
            if f.note:
                print(f"  {f.note}")
        print(f"\n{result.summary}")
        print(sep + "\n")


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-Forward Validation")
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--train-months", type=int, default=DEFAULT_TRAIN_MONTHS)
    parser.add_argument("--test-months", type=int, default=DEFAULT_TEST_MONTHS)
    parser.add_argument("--step-months", type=int, default=DEFAULT_STEP_MONTHS)
    args = parser.parse_args()

    symbols = args.symbols
    if not symbols:
        from src.config import load_and_validate_config
        cfg = load_and_validate_config(str(PROJECT_ROOT / "config" / "settings.yaml"))
        symbols = [item["symbol"] for item in cfg["watchlist"]]
        logger.info(f"Using watchlist: {symbols}")

    engine = WalkForwardEngine(
        train_months=args.train_months,
        test_months=args.test_months,
        step_months=args.step_months,
    )
    engine.run(symbols)


if __name__ == "__main__":
    main()
