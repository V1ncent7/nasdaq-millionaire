"""End-to-end Alpha158 + LightGBM walk-forward pipeline → SPY-overlay backtest.

This is the honest "absorb Qlib's SOTA baseline" script. It:

1. Loads 21y OHLCV for the production 100-stock universe (cached from
   previous runs when possible).
2. Builds the full Alpha158 feature panel for every (symbol, bar) via
   `src.data.alpha158_features.compute_alpha158_panel` — 154 factors,
   fully vectorised, fully point-in-time.
3. Trains a walk-forward LightGBM regressor. Walk-forward means one model
   per calendar year: train on all rows where `date < year_start − hold_days`
   (the `− hold_days` guard prevents target leakage), then predict every
   bar in that year. No single model touches future data.
4. Converts the predictions into BacktestSignal objects — top-decile BUY,
   bottom-decile SELL at each rebalance date (step_days apart).
5. Pipes the signals through `BacktestEngine.simulate_portfolio_with_spy_overlay`
   with the same defensive VIX config the cross-sectional pipeline uses.
6. Reports cumulative return, annualised return, Sharpe, MaxDD, Calmar,
   per-year breakdown, and SPY comparison.

Why walk-forward and not a single 70/30 split: the existing
`_compute_signals_ml` uses one train/test split, which means a model fit
on 2005-2019 data is applied to 2019-2026 — feature distributions drift
over 14 years, and the model becomes stale. Rolling retrains are how
institutions actually deploy ML signals.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_ml_model import FALLBACK_UNIVERSE  # noqa: E402
from src.data.alpha158_features import (  # noqa: E402
    FEATURE_NAMES,
    build_feature_target_frame,
)
from src.data.backtest import BacktestEngine  # noqa: E402
from src.data.models import BacktestSignal  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _select_mixed_universe(all_symbols: list[str], n: int) -> list[str]:
    late_ipo = {
        "PLTR", "RIVN", "ABNB", "UBER", "SHOP", "TTD", "SNPS", "CDNS",
        "CRWD", "PANW", "FTNT", "NOW", "INTC", "WBA", "VFC", "PARA",
        "MPW", "BBBY", "RIDE",
    }
    picked_late = [s for s in all_symbols if s in late_ipo]
    picked_mature = [s for s in all_symbols if s not in late_ipo][: n - len(picked_late)]
    return sorted(picked_mature + picked_late)[:n]


def _walk_forward_predict(
    frame: pd.DataFrame,
    hold_days: int,
    retrain_every_years: int = 1,
    lgb_params: dict | None = None,
) -> pd.DataFrame:
    """Expanding-window walk-forward LightGBM prediction.

    For each calendar year Y in the test range:
      train_mask = frame.date <  first_bar(Y) − hold_days
      test_mask  = first_bar(Y) ≤ frame.date < first_bar(Y+retrain_every_years)
    Fit LightGBM on train, predict test. Append to results.

    Returns the input frame augmented with a `pred` column for every
    bar in the test range (NaN for bars outside any test window).
    """
    import lightgbm as lgb

    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 6,
        "min_child_samples": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "verbose": -1,
    }
    if lgb_params:
        params.update(lgb_params)

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["pred"] = np.nan

    years = sorted(frame["date"].dt.year.unique())
    # First predicting year needs at least 2 full years of training data +
    # hold_days guard. We'll use years with idx >= 2 as prediction targets.
    if len(years) < 3:
        logger.warning("walk-forward needs ≥3 calendar years; got %d", len(years))
        return frame

    for anchor_idx in range(2, len(years), retrain_every_years):
        anchor_year = years[anchor_idx]
        upper_year_idx = min(anchor_idx + retrain_every_years, len(years))
        upper_year = years[upper_year_idx - 1] + 1 if upper_year_idx <= len(years) else None

        train_end = pd.Timestamp(anchor_year, 1, 1) - pd.Timedelta(days=hold_days + 1)
        test_start = pd.Timestamp(anchor_year, 1, 1)
        test_end = (
            pd.Timestamp(upper_year, 1, 1)
            if upper_year is not None else frame["date"].max() + pd.Timedelta(days=1)
        )

        train = frame[frame["date"] <= train_end]
        test = frame[(frame["date"] >= test_start) & (frame["date"] < test_end)]
        if len(train) < 500 or test.empty:
            continue

        X_train = train[FEATURE_NAMES].astype(np.float32).values
        y_train = train["fwd_return"].astype(np.float32).values
        X_test = test[FEATURE_NAMES].astype(np.float32).values

        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        frame.loc[test.index, "pred"] = preds
        logger.info(
            "wf train ≤%s (%d rows) → predict %s..%s (%d rows)  IC=%.4f",
            train_end.date(), len(train),
            test_start.date(), (test_end - pd.Timedelta(days=1)).date(), len(test),
            float(np.corrcoef(preds, test["fwd_return"].values)[0, 1])
            if len(test) > 5 else float("nan"),
        )

    return frame


def _signals_from_predictions(
    predicted: pd.DataFrame,
    panel: dict[str, pd.DataFrame],
    step_days: int,
    top_frac: float = 0.1,
) -> list[BacktestSignal]:
    """Convert LGB predictions into a BacktestSignal list for the overlay.

    Rebalance every `step_days` trading days. At each rebalance date t:
      - rank all stocks with a non-NaN `pred` by predicted return
      - top `top_frac` fraction → BUY, bottom `top_frac` → SELL
      - `forward_return_20d` (field is legacy-named) = actual fwd_return in %
    """
    predicted = predicted.dropna(subset=["pred"]).copy()
    if predicted.empty:
        return []

    predicted["date"] = pd.to_datetime(predicted["date"])
    all_dates = sorted(predicted["date"].unique())
    if not all_dates:
        return []

    # Pick every `step_days`-th date (business days already — these are
    # calendar dates of existing panel entries).
    chosen_dates = all_dates[::step_days]
    signals: list[BacktestSignal] = []

    for d in chosen_dates:
        grp = predicted[predicted["date"] == d]
        if len(grp) < 5:
            continue
        ranks_pct = rankdata(grp["pred"].values) / len(grp)
        grp = grp.assign(rank_pct=ranks_pct)

        buy_cut = 1.0 - top_frac
        sell_cut = top_frac

        for _, row in grp.iterrows():
            sym = row["symbol"]
            pred = float(row["pred"])
            fwd = float(row["fwd_return"]) * 100.0
            score = float(row["rank_pct"]) * 100.0

            if row["rank_pct"] >= buy_cut and pred > 0:
                sig = "BUY"
            elif row["rank_pct"] <= sell_cut and pred < 0:
                sig = "SELL"
            else:
                continue

            src = panel.get(sym)
            if src is None:
                continue
            try:
                # Price at signal = close on date d
                idx_pos = src.index.get_loc(d)
                price = float(src["Close"].iloc[idx_pos]) if isinstance(src["Close"].iloc[idx_pos], (int, float, np.floating)) else float(src["Close"].iloc[idx_pos].item())
            except Exception:
                continue

            signals.append(BacktestSignal(
                date=pd.Timestamp(d).strftime("%Y-%m-%d"),
                symbol=sym,
                signal=sig,
                quant_score=round(score, 2),
                price_at_signal=round(price, 4),
                forward_return_20d=round(fwd, 4),
                correct=(fwd > 0) if sig == "BUY" else (fwd < 0),
            ))

    return signals


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--years", type=float, default=21.0)
    p.add_argument("--hold-days", type=int, default=60)
    p.add_argument("--step-days", type=int, default=60)
    p.add_argument("--universe-size", type=int, default=100)
    p.add_argument("--top-frac", type=float, default=0.1,
                   help="Top/bottom fraction per rebalance date (default 10%).")
    p.add_argument("--retrain-every-years", type=int, default=1)
    p.add_argument("--tc-bps", type=float, default=15.0)
    p.add_argument("--max-concurrent", type=int, default=10)
    p.add_argument("--crisis-equity-min", type=float, default=0.3)
    p.add_argument("--vix-max", type=float, default=30.0)
    p.add_argument("--vix-neutral", type=float, default=15.0)
    args = p.parse_args()

    symbols = _select_mixed_universe(FALLBACK_UNIVERSE, n=args.universe_size)
    logger.info("Universe: %d symbols", len(symbols))

    # 1. Download OHLCV panel via the existing cache-aware helper.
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
        return

    # 2. Alpha158 feature panel + fwd return target
    logger.info("Computing Alpha158 factor panel (%d features per bar)...",
                len(FEATURE_NAMES))
    frame = build_feature_target_frame(
        history, hold_days=args.hold_days, min_lookback=65,
    )
    logger.info("Feature panel: %d rows across %d symbols",
                len(frame), frame["symbol"].nunique())
    if frame.empty:
        logger.error("Empty feature panel; aborting")
        return

    # 3. Walk-forward LightGBM
    logger.info("Training walk-forward LightGBM (retrain every %d year)...",
                args.retrain_every_years)
    predicted = _walk_forward_predict(
        frame, hold_days=args.hold_days,
        retrain_every_years=args.retrain_every_years,
    )
    n_pred = int(predicted["pred"].notna().sum())
    logger.info("Predictions available on %d bars", n_pred)
    if n_pred == 0:
        logger.error("No out-of-sample predictions; aborting")
        return

    # 4. Rank → BUY/SELL signals
    signals = _signals_from_predictions(
        predicted, history, step_days=args.step_days, top_frac=args.top_frac,
    )
    n_buy = sum(1 for s in signals if s.signal == "BUY")
    n_sell = sum(1 for s in signals if s.signal == "SELL")
    logger.info("Generated %d signals (%d BUY, %d SELL)",
                len(signals), n_buy, n_sell)
    if not signals:
        return

    # 5. Pipe through the SPY-overlay simulator for an honest equity curve.
    from datetime import timedelta as _td
    spy_df = engine._download_spy_ohlcv(
        datetime.today() - _td(days=int(args.years * 365.25) + 60),
        datetime.today(),
    )
    vix_series = None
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

    engine.simulate_portfolio_with_spy_overlay(
        signals,
        spy_df=spy_df,
        tc_bps_per_side=args.tc_bps,
        vix_series=vix_series,
        vix_neutral=args.vix_neutral,
        vix_max=args.vix_max,
        crisis_equity_min=args.crisis_equity_min,
        max_concurrent_positions=args.max_concurrent,
    )

    # 6. Report from the persisted parquet (same contract as baseline script)
    eq_path = Path("data/portfolio_history.parquet")
    if not eq_path.exists():
        logger.warning("portfolio_history.parquet missing — nothing to report")
        return
    returns = pd.read_parquet(eq_path)
    wealth = (1 + returns["strategy"]).cumprod()
    cum = float(wealth.iloc[-1] - 1) * 100
    daily_mean = float(returns["strategy"].mean()) * 252 * 100
    daily_std = float(returns["strategy"].std()) * (252 ** 0.5) * 100
    sharpe = daily_mean / daily_std if daily_std > 0 else 0.0
    run_max = wealth.cummax()
    dd = (wealth - run_max) / run_max
    max_dd = float(dd.min()) * 100
    calmar = (daily_mean / abs(max_dd)) if max_dd < 0 else float("inf")

    logger.info("─" * 70)
    logger.info("Alpha158 + LightGBM walk-forward + SPY-overlay, 21y honest test")
    logger.info("─" * 70)
    logger.info("  Cumulative return : %+.2f%%", cum)
    logger.info("  Annualised return : %+.2f%%", daily_mean)
    logger.info("  Annualised vol    : %.2f%%", daily_std)
    logger.info("  Sharpe            : %.2f", sharpe)
    logger.info("  Max drawdown      : %+.2f%%", max_dd)
    logger.info("  Calmar ratio      : %.2f", calmar)

    idx = pd.DatetimeIndex(returns.index)
    returns.index = idx
    yearly = returns.groupby(idx.year)["strategy"].agg(
        ann_return=lambda s: s.mean() * 252 * 100,
        ann_vol=lambda s: s.std() * (252 ** 0.5) * 100,
        n_days="count",
    )
    yearly["sharpe"] = yearly["ann_return"] / yearly["ann_vol"].replace(0, float("nan"))
    logger.info("─" * 70)
    logger.info("Per-year breakdown:")
    for year, row in yearly.iterrows():
        logger.info(
            "  %d: ann_ret=%+7.2f%%  vol=%5.2f%%  sharpe=%+5.2f  n=%dd",
            year, row["ann_return"], row["ann_vol"], row["sharpe"], int(row["n_days"]),
        )

    # SPY benchmark on identical calendar
    try:
        import yfinance as yf
        spy_start = (pd.Timestamp(returns.index[0]) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        spy_end = (pd.Timestamp(returns.index[-1]) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        spy_raw = yf.download("SPY", start=spy_start, end=spy_end,
                              auto_adjust=True, progress=False)
        if spy_raw is not None and not spy_raw.empty:
            if isinstance(spy_raw.columns, pd.MultiIndex):
                spy_raw.columns = spy_raw.columns.droplevel(1)
            spy_close = spy_raw["Close"].astype(float)
            s_idx = pd.DatetimeIndex(spy_close.index)
            if s_idx.tz is not None:
                s_idx = s_idx.tz_localize(None)
                spy_close.index = s_idx
            spy_close = spy_close.reindex(returns.index).ffill()
            spy_rets = spy_close.pct_change().dropna()
            spy_wealth = (1 + spy_rets).cumprod()
            spy_cum = float(spy_wealth.iloc[-1] - 1) * 100
            spy_ann = float(spy_rets.mean()) * 252 * 100
            spy_std = float(spy_rets.std()) * (252 ** 0.5) * 100
            spy_sharpe = spy_ann / spy_std if spy_std > 0 else 0.0
            spy_run = spy_wealth.cummax()
            spy_dd = (spy_wealth - spy_run) / spy_run
            spy_max_dd = float(spy_dd.min()) * 100
            logger.info("─" * 70)
            logger.info("SPY buy-and-hold (same calendar):")
            logger.info("  Cumulative return : %+.2f%%", spy_cum)
            logger.info("  Annualised return : %+.2f%%", spy_ann)
            logger.info("  Sharpe            : %.2f", spy_sharpe)
            logger.info("  Max drawdown      : %+.2f%%", spy_max_dd)
            logger.info("─" * 70)
            logger.info("VERDICT vs SPY:")
            logger.info("  Return delta      : %+.2f%%", cum - spy_cum)
            logger.info("  Sharpe delta      : %+.2f", sharpe - spy_sharpe)
            logger.info("  MaxDD delta       : %+.2f%% (higher=better)",
                        max_dd - spy_max_dd)
            if sharpe > spy_sharpe and cum > spy_cum:
                verdict = "BEATS SPY on both return AND Sharpe"
            elif cum > spy_cum:
                verdict = "Beats SPY on return only"
            elif sharpe > spy_sharpe:
                verdict = "Lower return but better Sharpe"
            else:
                verdict = "TRAILS SPY on both metrics"
            logger.info("  Verdict           : %s", verdict)
    except Exception as e:
        logger.warning("SPY comparison failed: %s", e)


if __name__ == "__main__":
    main()
