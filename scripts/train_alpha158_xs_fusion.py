"""Alpha158 × Cross-Sectional score fusion — weight sweep.

Combines the two best-performing signal models discovered in Rounds 1-3:

  1. **Alpha158 + walk-forward LightGBM** (scripts/train_alpha158_lgb.py):
     Sharpe 1.71 @ MaxDD −27.6%. Highest raw information coefficient,
     but less defensive than the cross-sectional composite in drawdowns.

  2. **Cross-sectional composite scorer** (src/data/cross_sectional_score.py):
     Sharpe 1.70 @ MaxDD −20.5%. Tighter drawdowns thanks to multi-factor
     diversification (momentum + mean-reversion + trend + RS-SPY).

Hypothesis — the two signals have different failure modes and can be
z-score-blended to get Alpha158's Sharpe edge with cross-sectional's DD
control. At each rebalance date `d`:

    alpha_z = zscore(lgb_pred[d, :])
    xs_z    = zscore(xs_composite[d, :])
    fused   = w * alpha_z + (1 - w) * xs_z

Top-`top_frac` fraction of `fused` → BUY, bottom-`top_frac` → SELL. The
signals are piped through `simulate_portfolio_with_dynamic_exits` with
the breadth-10/60 rule from the deployable daily exit monitor.

Usage:

    .venv/bin/python scripts/train_alpha158_xs_fusion.py \\
        --weights 0.3,0.5,0.7 --years 21 --step-days 60

The walk-forward LGB fit and cross-sectional score grid are computed
ONCE and shared across all weight runs (they dominate wall-clock time).
Each weight is a light post-hoc blend + backtest.

Target: Sharpe ≥ 1.71 AND MaxDD ≈ −20%.
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_alpha158_lgb import (  # noqa: E402
    _select_mixed_universe,
    _walk_forward_predict,
)
from scripts.train_ml_model import FALLBACK_UNIVERSE  # noqa: E402
from src.data.alpha158_features import (  # noqa: E402
    FEATURE_NAMES,
    build_feature_target_frame,
)
from src.data.backtest import BacktestEngine  # noqa: E402
from src.data.cross_sectional_score import CrossSectionalScorer  # noqa: E402
from src.data.models import BacktestSignal  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SweepResult:
    """Summary row for one weight run — easy to dump as a table at the end."""

    weight: float
    cum_return: float
    ann_return: float
    sharpe: float
    max_dd: float
    calmar: float
    n_signals: int


def _zscore(values: pd.Series) -> pd.Series:
    """Z-score that is robust to a constant series (σ=0) — returns 0s."""
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    if std == 0 or not np.isfinite(std):
        return pd.Series(0.0, index=values.index)
    return (values - mean) / std


def _build_fused_signals(
    predicted: pd.DataFrame,
    xs_scores_by_date: dict[pd.Timestamp, dict[str, float]],
    panel: dict[str, pd.DataFrame],
    step_days: int,
    top_frac: float,
    weight_alpha158: float,
) -> list[BacktestSignal]:
    """Blend Alpha158 `pred` with cross-sectional composite, emit signals.

    For each rebalance date (every `step_days` predicted dates):
      1. Take Alpha158 pred for every alive symbol → z-score.
      2. Take cross-sectional composite (0-100 percentile) → z-score.
      3. Blend: fused = w × alpha_z + (1-w) × xs_z (symbols missing from
         one side inherit 0 for that component — better than dropping
         since both models produce some NaNs independently).
      4. Rank fused, pick top/bottom `top_frac` → BUY/SELL signals.
    """
    predicted = predicted.dropna(subset=["pred"]).copy()
    if predicted.empty:
        return []
    predicted["date"] = pd.to_datetime(predicted["date"])

    all_dates = sorted(predicted["date"].unique())
    chosen_dates = [pd.Timestamp(d) for d in all_dates[::step_days]]

    signals: list[BacktestSignal] = []
    n_dates_fused = 0
    n_dates_xs_missing = 0
    for d in chosen_dates:
        grp = predicted[predicted["date"] == d]
        if len(grp) < 5:
            continue

        alpha_series = pd.Series(grp["pred"].values, index=grp["symbol"].values)
        alpha_z = _zscore(alpha_series)

        xs_raw = xs_scores_by_date.get(pd.Timestamp(d))
        if xs_raw:
            xs_series = pd.Series(xs_raw, dtype=float)
            xs_z = _zscore(xs_series)
            # Blend: align indexes; symbols missing on either side contribute 0.
            universe = alpha_z.index.union(xs_z.index)
            alpha_aligned = alpha_z.reindex(universe).fillna(0.0)
            xs_aligned = xs_z.reindex(universe).fillna(0.0)
            fused = (
                weight_alpha158 * alpha_aligned
                + (1.0 - weight_alpha158) * xs_aligned
            )
            n_dates_fused += 1
        else:
            # No xs score on this date (shouldn't normally happen once the
            # universe is warm); fall back to pure Alpha158.
            fused = alpha_z
            n_dates_xs_missing += 1

        fused = fused.sort_values()
        n = len(fused)
        if n < 5:
            continue

        buy_cut = int(n * (1.0 - top_frac))
        sell_cut = int(n * top_frac)

        buy_syms = set(fused.iloc[buy_cut:].index)
        sell_syms = set(fused.iloc[:sell_cut].index)

        for _, row in grp.iterrows():
            sym = row["symbol"]
            is_buy = sym in buy_syms
            is_sell = sym in sell_syms
            if not (is_buy or is_sell):
                continue
            pred = float(row["pred"])
            if is_buy and pred <= 0:
                continue
            if is_sell and pred >= 0:
                continue

            src = panel.get(sym)
            if src is None:
                continue
            try:
                idx_pos = src.index.get_loc(d)
                raw_price = src["Close"].iloc[idx_pos]
                price = (
                    float(raw_price)
                    if isinstance(raw_price, (int, float, np.floating))
                    else float(raw_price.item())
                )
            except Exception:
                continue

            fwd = float(row["fwd_return"]) * 100.0
            # Score in 0-100 rank space for readability
            rank_pct = (fused.index.get_loc(sym) + 1) / n * 100.0
            sig = "BUY" if is_buy else "SELL"
            signals.append(BacktestSignal(
                date=pd.Timestamp(d).strftime("%Y-%m-%d"),
                symbol=sym,
                signal=sig,
                quant_score=round(float(rank_pct), 2),
                price_at_signal=round(price, 4),
                forward_return_20d=round(fwd, 4),
                correct=(fwd > 0) if sig == "BUY" else (fwd < 0),
            ))

    logger.info(
        "Fusion signals — w=%.2f  dates_fused=%d  dates_xs_missing=%d  signals=%d",
        weight_alpha158, n_dates_fused, n_dates_xs_missing, len(signals),
    )
    return signals


def _precompute_xs_scores(
    scorer: CrossSectionalScorer,
    rebalance_dates: list[pd.Timestamp],
) -> dict[pd.Timestamp, dict[str, float]]:
    """Score cross-sectionally at every rebalance date, once.

    Returns {date: {symbol: composite_0_100}}.
    """
    out: dict[pd.Timestamp, dict[str, float]] = {}
    for d in rebalance_dates:
        fs = scorer.score_at_date(d)
        if fs.composite:
            out[pd.Timestamp(d)] = dict(fs.composite)
    logger.info("Cross-sectional scores computed for %d rebalance dates",
                len(out))
    return out


def _equity_stats(returns: pd.DataFrame) -> tuple[float, float, float, float, float]:
    """Extract (cum, ann, sharpe, maxDD, calmar) from a strategy return series."""
    wealth = (1 + returns["strategy"]).cumprod()
    cum = float(wealth.iloc[-1] - 1) * 100
    daily_mean = float(returns["strategy"].mean()) * 252 * 100
    daily_std = float(returns["strategy"].std()) * (252 ** 0.5) * 100
    sharpe = daily_mean / daily_std if daily_std > 0 else 0.0
    run_max = wealth.cummax()
    dd = (wealth - run_max) / run_max
    max_dd = float(dd.min()) * 100
    calmar = (daily_mean / abs(max_dd)) if max_dd < 0 else float("inf")
    return cum, daily_mean, sharpe, max_dd, calmar


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--years", type=float, default=21.0)
    p.add_argument("--hold-days", type=int, default=60)
    p.add_argument("--step-days", type=int, default=60)
    p.add_argument("--universe-size", type=int, default=100)
    p.add_argument("--top-frac", type=float, default=0.1)
    p.add_argument("--retrain-every-years", type=int, default=1)
    p.add_argument("--weights", type=str, default="0.3,0.5,0.7",
                   help="Comma-separated list of alpha158-weight values to "
                        "sweep. 1.0 = pure Alpha158, 0.0 = pure XS composite.")
    p.add_argument("--tc-bps", type=float, default=15.0)
    p.add_argument("--max-concurrent", type=int, default=10)
    p.add_argument("--crisis-equity-min", type=float, default=0.3)
    p.add_argument("--vix-max", type=float, default=30.0)
    p.add_argument("--vix-neutral", type=float, default=15.0)
    p.add_argument("--trailing-mode", type=str, default="chandelier",
                   choices=["chandelier", "fixed_pct", "none"])
    p.add_argument("--trailing-stop", type=float, default=0.15)
    p.add_argument("--chandelier-atr-window", type=int, default=22)
    p.add_argument("--chandelier-atr-k", type=float, default=3.0)
    p.add_argument("--breadth-dd", type=float, default=0.10)
    p.add_argument("--breadth-fraction", type=float, default=0.60)
    args = p.parse_args()

    try:
        weights = [float(w.strip()) for w in args.weights.split(",") if w.strip()]
    except ValueError as e:
        logger.error("--weights must be comma-separated floats: %s", e)
        return 2
    if not weights:
        logger.error("--weights produced no values")
        return 2
    for w in weights:
        if not 0.0 <= w <= 1.0:
            logger.error("weight %.2f outside [0, 1]", w)
            return 2

    # 1. Universe + OHLCV panel (shared across runs)
    symbols = _select_mixed_universe(FALLBACK_UNIVERSE, n=args.universe_size)
    logger.info("Universe: %d symbols", len(symbols))

    cfg = {
        "backtest": {
            "lookback_years": args.years,
            "hold_days": args.hold_days,
            "step_days": args.step_days,
            "results_dir": "out/backtest",
            "tc_bps_per_side": args.tc_bps,
        },
    }
    engine = BacktestEngine(config=cfg)
    history = engine._download(symbols)
    logger.info("Usable history: %d/%d symbols", len(history), len(symbols))
    if not history:
        logger.error("No OHLCV downloaded; aborting")
        return 1

    # 2. Alpha158 panel + walk-forward LGB (once)
    logger.info("Computing Alpha158 feature panel (%d factors)...",
                len(FEATURE_NAMES))
    frame = build_feature_target_frame(
        history, hold_days=args.hold_days, min_lookback=65,
    )
    logger.info("Feature panel: %d rows × %d symbols",
                len(frame), frame["symbol"].nunique())
    if frame.empty:
        logger.error("Empty feature panel; aborting")
        return 1

    logger.info("Training walk-forward LightGBM...")
    predicted = _walk_forward_predict(
        frame, hold_days=args.hold_days,
        retrain_every_years=args.retrain_every_years,
    )
    n_pred = int(predicted["pred"].notna().sum())
    logger.info("Out-of-sample predictions: %d bars", n_pred)
    if n_pred == 0:
        logger.error("No predictions produced; aborting")
        return 1

    # 3. SPY + VIX series (shared across runs)
    from datetime import timedelta as _td
    spy_df = engine._download_spy_ohlcv(
        datetime.today() - _td(days=int(args.years * 365.25) + 60),
        datetime.today(),
    )
    vix_series: Optional[pd.Series] = None
    try:
        import yfinance as yf
        raw_vix = yf.download(
            "^VIX",
            start=(datetime.today() - _td(days=int(args.years * 365.25) + 60)).strftime("%Y-%m-%d"),
            end=datetime.today().strftime("%Y-%m-%d"),
            auto_adjust=True, progress=False,
        )
        if raw_vix is not None and not raw_vix.empty:
            if isinstance(raw_vix.columns, pd.MultiIndex):
                raw_vix.columns = raw_vix.columns.droplevel(1)
            vix_series = raw_vix["Close"].astype(float)
    except Exception as e:
        logger.warning("VIX download failed: %s — running without regime scaler", e)

    # 4. Cross-sectional scores at every rebalance date (once)
    logger.info("Building cross-sectional scorer on %d symbols...", len(history))
    scorer = CrossSectionalScorer(
        universe_ohlcv=history,
        hold_days=args.hold_days,
        spy_df=spy_df,
    )
    predicted_dates = sorted(pd.to_datetime(predicted.dropna(subset=["pred"])["date"]).unique())
    rebalance_dates = [pd.Timestamp(d) for d in predicted_dates[::args.step_days]]
    xs_scores = _precompute_xs_scores(scorer, rebalance_dates)

    # 5. Sweep weights
    results: list[SweepResult] = []
    for w in weights:
        logger.info("─" * 70)
        logger.info("Fusion run — weight_alpha158=%.2f (xs_weight=%.2f)",
                    w, 1.0 - w)

        signals = _build_fused_signals(
            predicted=predicted,
            xs_scores_by_date=xs_scores,
            panel=history,
            step_days=args.step_days,
            top_frac=args.top_frac,
            weight_alpha158=w,
        )
        n_buy = sum(1 for s in signals if s.signal == "BUY")
        n_sell = sum(1 for s in signals if s.signal == "SELL")
        logger.info("  Signals: %d total (%d BUY / %d SELL)",
                    len(signals), n_buy, n_sell)
        if not signals:
            results.append(SweepResult(w, 0, 0, 0, 0, 0, 0))
            continue

        engine.simulate_portfolio_with_dynamic_exits(
            signals,
            spy_df=spy_df,
            ohlcv_panel=history,
            vix_series=vix_series,
            vix_neutral=args.vix_neutral,
            vix_max=args.vix_max,
            crisis_equity_min=args.crisis_equity_min,
            max_concurrent_positions=args.max_concurrent,
            tc_bps_per_side=args.tc_bps,
            trailing_stop_pct=args.trailing_stop,
            trailing_stop_mode=args.trailing_mode,
            chandelier_atr_window=args.chandelier_atr_window,
            chandelier_atr_k=args.chandelier_atr_k,
            breadth_exit_enabled=True,
            breadth_dd_threshold=args.breadth_dd,
            breadth_fraction_threshold=args.breadth_fraction,
        )

        eq_path = Path("data/portfolio_history.parquet")
        if not eq_path.exists():
            logger.warning("portfolio_history.parquet missing after run w=%.2f", w)
            results.append(SweepResult(w, 0, 0, 0, 0, 0, len(signals)))
            continue
        returns = pd.read_parquet(eq_path)
        cum, ann, sharpe, max_dd, calmar = _equity_stats(returns)
        logger.info(
            "  w=%.2f → cum=%+.2f%%  ann=%+.2f%%  Sharpe=%.2f  MaxDD=%+.2f%%  Calmar=%.2f",
            w, cum, ann, sharpe, max_dd, calmar,
        )
        results.append(SweepResult(w, cum, ann, sharpe, max_dd, calmar, len(signals)))

    # 6. Summary table
    logger.info("═" * 70)
    logger.info("FUSION SWEEP SUMMARY  (α-weight → XS-weight = 1 − α-weight)")
    logger.info("═" * 70)
    logger.info("  %-8s  %-10s  %-10s  %-7s  %-10s  %-7s  %-8s",
                "α-wt", "CumRet", "AnnRet", "Sharpe", "MaxDD", "Calmar", "Signals")
    for r in results:
        logger.info(
            "  %-8.2f  %+9.2f%%  %+9.2f%%  %7.2f  %+9.2f%%  %7.2f  %8d",
            r.weight, r.cum_return, r.ann_return, r.sharpe,
            r.max_dd, r.calmar, r.n_signals,
        )
    logger.info("═" * 70)
    best_sharpe = max(results, key=lambda r: r.sharpe)
    best_calmar = max(results, key=lambda r: r.calmar)
    logger.info("Best Sharpe : w=%.2f  Sharpe=%.2f  MaxDD=%+.2f%%",
                best_sharpe.weight, best_sharpe.sharpe, best_sharpe.max_dd)
    logger.info("Best Calmar : w=%.2f  Calmar=%.2f  Sharpe=%.2f",
                best_calmar.weight, best_calmar.calmar, best_calmar.sharpe)
    return 0


if __name__ == "__main__":
    sys.exit(main())
