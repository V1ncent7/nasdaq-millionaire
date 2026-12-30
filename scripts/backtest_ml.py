#!/usr/bin/env python3
"""Walk-forward ML model backtester with transaction cost simulation.

Trains on a rolling window, tests on the next period, and measures:
- Spearman IC per period
- Simulated portfolio Sharpe / Sortino / max-drawdown with transaction costs
- Performance by market regime (VIX level)

Usage:
    python scripts/backtest_ml.py --years 7 --train-years 3 --test-years 1
    python scripts/backtest_ml.py --max-symbols 30 --train-years 2 --test-years 1 --step-months 6
"""

import argparse
import logging
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_ml_model import (
    download_history,
    download_fundamentals,
    build_training_dataset,
    train_model,
    FALLBACK_UNIVERSE,
    SECTOR_MAP,
    HOLD_DAYS,
    DEAD_BAND,
)

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

TC_BPS = 5.0          # one-way transaction cost
TOP_N = 10            # long positions per period
BOT_N = 10            # short positions per period (0 = long-only)
LONG_ONLY = True      # set False for L/S


def _ic(preds: np.ndarray, actuals: np.ndarray) -> float:
    if len(preds) < 5:
        return float("nan")
    ic, _ = spearmanr(preds, actuals)
    return float(ic) if not np.isnan(ic) else 0.0


def simulate_long_only(
    ranked_symbols: list[str],
    fwd_returns: dict[str, float],
    prev_holdings: set[str],
    top_n: int = TOP_N,
    tc_bps: float = TC_BPS,
) -> tuple[float, set[str]]:
    """Long-only simulation: equal-weight top-N, apply TC on changes."""
    new_holdings = set(ranked_symbols[:top_n])
    entered = new_holdings - prev_holdings
    exited = prev_holdings - new_holdings

    # Gross return of portfolio
    returns = [fwd_returns.get(sym, 0.0) for sym in new_holdings]
    gross_ret = float(np.mean(returns)) if returns else 0.0

    # Transaction cost: 2×TC_BPS per entered/exited stock (round-trip)
    turnover = (len(entered) + len(exited)) / max(top_n, 1)
    tc = turnover * tc_bps / 10000

    net_ret = gross_ret - tc
    return net_ret, new_holdings


def run_walk_forward(
    history: dict[str, pd.DataFrame],
    fundamentals: dict,
    analyst_data: dict | None,
    vix_daily: pd.DataFrame | None,
    spy_df: pd.DataFrame | None,
    train_days: int,
    test_days: int,
    step_days: int,
    optuna_trials: int = 0,
    hold_days: int = HOLD_DAYS,
    eval_model_path: str | None = None,
    expanding: bool = False,
) -> pd.DataFrame:
    """Run rolling walk-forward backtest.

    For each window:
      1. Build training set from [window_start, train_end]
      2. Train LightGBM regressor
      3. Rank once at the first test close, before reading forward prices
      4. Price the frozen top-N at a common exit date where available
      5. Record coverage, IC, returns, and regime metrics
    """
    if min(train_days, test_days, step_days, hold_days) <= 0:
        raise ValueError("Window sizes, step and hold_days must be positive")
    # Keep the legacy argument for existing callers. A current snapshot cannot
    # be replayed until we have dated, as-of records for both fit and prediction.
    if analyst_data:
        logger.warning("Ignoring undated analyst snapshots in historical backtests")

    # Find date range from history
    all_dates = sorted(set(
        d.strftime("%Y-%m-%d")
        for df in history.values()
        for d in df.index
    ))
    if len(all_dates) < train_days + test_days:
        logger.warning(f"Insufficient dates ({len(all_dates)}) for walk-forward")
        return pd.DataFrame()

    results = []
    prev_holdings: set[str] = set()

    # Advance the prediction boundary even if training or prediction is skipped.
    for train_end_idx in range(train_days, len(all_dates) - test_days + 1, step_days):
        window_start = 0 if expanding else train_end_idx - train_days
        test_end_idx = train_end_idx + test_days
        train_start_date = all_dates[window_start]
        train_end_date = all_dates[train_end_idx - 1]
        test_start_date = all_dates[train_end_idx]
        test_end_date = all_dates[min(test_end_idx - 1, len(all_dates) - 1)]

        logger.info(
            f"Window: train [{train_start_date} → {train_end_date}]  "
            f"test [{test_start_date} → {test_end_date}]"
        )

        # If using a pre-trained eval model, skip training entirely
        if eval_model_path is not None:
            import pickle as _pickle
            with open(eval_model_path, "rb") as _f:
                payload = _pickle.load(_f)
            # For ensemble models, use canonical single model (20d or first)
            if "horizons" in payload:
                horizons = payload["horizons"]
                canonical = 20 if 20 in horizons else next(iter(horizons))
                payload = horizons[canonical]
            logger.info(f"Using pre-trained model: {eval_model_path}")
            n_train_samples = 0  # pre-trained, no per-window training
        else:
            def training_slice(frame):
                days = frame.index.strftime("%Y-%m-%d")
                return frame[(days >= train_start_date) & (days <= train_end_date)]

            train_history = {}
            for sym, frame in history.items():
                sliced = training_slice(frame)
                if len(sliced) > 120:
                    train_history[sym] = sliced
            if not train_history:
                continue

            train_vix = training_slice(vix_daily) if vix_daily is not None else None
            train_spy = training_slice(spy_df) if spy_df is not None else None

            try:
                X, y, dates = build_training_dataset(
                    train_history,
                    spy_df=train_spy,
                    fundamentals=fundamentals,
                    vix_daily=train_vix,
                    analyst_data=None,
                    hold_days=hold_days,
                    step_days=max(5, hold_days // 2),
                    dead_band=DEAD_BAND,
                    cross_section=True,
                    sector_map=SECTOR_MAP,
                    quintile_labels=True,
                )
            except Exception as e:
                logger.warning(f"Dataset build failed: {e}")
                continue

            if len(X) < 200:
                logger.info(f"Skipping window — only {len(X)} training samples")
                continue
            n_train_samples = len(X)

            # Train model (light: no optuna unless requested)
            try:
                payload = train_model(
                    X, y, dates,
                    hold_days=hold_days,
                    walk_forward=False,    # skip CPCV in backtest for speed
                    quantile_transform=True,
                    optuna_trials=optuna_trials,
                    feature_prune=True,
                )
            except Exception as e:
                logger.warning(f"Training failed: {e}")
                continue

        model = payload["model"]
        qt = payload.get("quantile_transformer")
        feat_names = payload.get("feature_names", [])
        platt = payload.get("platt_scaler")
        pred_scaler = payload.get("pred_scaler")

        # ── Predict on test period ────────────────────────────────────────────
        # We need features for test dates — use full history up to each test date
        preds_by_sym: dict[str, float] = {}
        entry_prices: dict[str, float] = {}

        from src.data.alpha_features import (
            compute_alpha_features, FEATURE_NAMES,
            precompute_mkt_context, get_fund_features_for_date,
            get_macro_features_for_date, MKT_FEATURE_NAMES,
            FUND_FEATURE_NAMES, MACRO_FEATURE_NAMES,
        )

        # Use the first bar of the test window as prediction date
        pred_date = test_start_date

        # ── Pre-compute shared context for the prediction date ────────────────
        # SPY market context (MKT_* features)
        _neutral_mkt = pd.Series({f: 0.0 for f in MKT_FEATURE_NAMES})
        mkt_by_date = precompute_mkt_context(spy_df) if spy_df is not None else {}
        pred_mkt = mkt_by_date.get(pred_date, _neutral_mkt)

        # Macro context (MACRO_* features)
        pred_macro = get_macro_features_for_date(vix_daily, pred_date)

        # ── Collect raw features for all symbols at pred_date ─────────────────
        raw_feats_by_sym: dict[str, pd.Series] = {}
        for sym, df in history.items():
            df_up_to = df[df.index.strftime("%Y-%m-%d") <= pred_date]
            if len(df_up_to) < 120 or df_up_to.index[-1].strftime("%Y-%m-%d") != pred_date:
                continue
            if pd.isna(df_up_to["Close"].iloc[-1]):
                continue
            entry = float(df_up_to["Close"].iloc[-1])
            if not np.isfinite(entry) or entry <= 0:
                continue

            feats = compute_alpha_features(df_up_to.iloc[-300:], min_bars=120)
            if feats is None:
                continue

            # Inject shared context into features (same as training pipeline)
            feats.update(pred_mkt)
            feats.update(pred_macro)

            # FUND_* features
            fund_daily = (fundamentals or {}).get(sym)
            fund_ctx = get_fund_features_for_date(fund_daily, pred_date)
            feats.update(fund_ctx)

            # Recompute interaction terms with all base features populated
            feats["IX_RSI_x_ATR"]      = feats.get("RSI14", 0) * feats.get("ATR_PCT", 0)
            feats["IX_MOM_x_VOL"]      = feats.get("MOM_12_1", 0) * feats.get("STD_60", 0)
            feats["IX_MKT_x_BETA"]     = feats.get("MKT_ROC_60", 0) * feats.get("BETA_60", 0)
            feats["IX_VALUE_x_GROWTH"] = feats.get("FUND_NET_MARGIN", 0) * feats.get("FUND_REV_GROWTH", 0)
            feats["IX_FLOW_x_MOM"]     = feats.get("VMA_5", 0) * feats.get("ROC_20", 0)

            raw_feats_by_sym[sym] = feats
            entry_prices[sym] = entry

        # ── Cross-sectional rank features (computed across full universe) ─────
        if raw_feats_by_sym:
            syms_list = list(raw_feats_by_sym.keys())
            for rank_name, src_feat in [
                ("PEER_MOM_RANK", "ROC_20"),
                ("PEER_VALUE_RANK", "FUND_NET_MARGIN"),
                ("PEER_VOL_RANK", "STD_20"),
            ]:
                vals = np.array([float(raw_feats_by_sym[s].get(src_feat, 0.0)) for s in syms_list])
                if vals.std() > 0:
                    from scipy.stats import rankdata
                    ranks = rankdata(vals) / len(vals)
                else:
                    ranks = np.full(len(vals), 0.5)
                for i, s in enumerate(syms_list):
                    raw_feats_by_sym[s][rank_name] = float(ranks[i])

        # ── Build aligned feature matrices and predict ────────────────────────
        raw_preds_by_sym: dict[str, float] = {}
        for sym, feats in raw_feats_by_sym.items():
            feats_aligned = pd.Series(
                {f: feats.get(f, 0.0) for f in FEATURE_NAMES}, dtype=float
            )

            X_pred = feats_aligned.to_frame().T
            if feat_names:
                X_pred = X_pred.reindex(columns=feat_names, fill_value=0.0)

            if qt is not None:
                try:
                    X_pred = pd.DataFrame(
                        qt.transform(X_pred), columns=X_pred.columns
                    )
                except Exception:
                    pass

            raw_preds_by_sym[sym] = float(model.predict(X_pred)[0])

        # Cross-sectional rank normalisation: always produces uniform [0,1] spread
        # regardless of how compressed the raw prediction distribution is.
        if raw_preds_by_sym:
            from scipy.stats import rankdata as _rankdata
            syms_ordered = list(raw_preds_by_sym.keys())
            raw_vals = np.array([raw_preds_by_sym[s] for s in syms_ordered])
            if raw_vals.std() > 1e-8:
                ranks = _rankdata(raw_vals) / len(raw_vals)
            else:
                ranks = np.full(len(raw_vals), 0.5)
            for s, r in zip(syms_ordered, ranks):
                preds_by_sym[s] = float(r)

        if len(preds_by_sym) < 10:
            continue

        # Freeze the decision before observing ANY future quote. Missing outcomes
        # must never cause the next-best symbol to take a selected symbol's place.
        ranked = sorted(preds_by_sym, key=lambda sym: (-preds_by_sym[sym], sym))
        top_symbols = ranked[:TOP_N]
        new_holdings = set(top_symbols)

        # Use one calendar date for every exit. A suspension must not extend
        # one symbol's holding period or be silently priced at zero return.
        exit_idx = train_end_idx + hold_days
        exit_date = all_dates[exit_idx] if exit_idx < len(all_dates) else None
        actual_by_sym = dict.fromkeys(ranked, float("nan"))
        if exit_date is not None:
            for sym in ranked:
                frame = history[sym]
                quotes = frame.loc[frame.index.strftime("%Y-%m-%d") == exit_date, "Close"]
                if len(quotes) == 1 and pd.notna(quotes.iloc[0]):
                    price = float(quotes.iloc[0])
                    if np.isfinite(price) and price >= 0:
                        actual_by_sym[sym] = price / entry_prices[sym] - 1.0

        missing = [sym for sym in ranked if not np.isfinite(actual_by_sym[sym])]
        if missing:
            logger.warning("Incomplete exit quotes on %s for decision %s: %s",
                           exit_date, pred_date, ", ".join(missing))
        preds_arr = np.array([preds_by_sym[s] for s in ranked])
        actuals_arr = np.array([actual_by_sym[s] for s in ranked])
        period_ic = float("nan") if missing else _ic(preds_arr, actuals_arr)
        avg_long_ret = float(np.mean([actual_by_sym[s] for s in top_symbols]))

        # Turnover calculation
        entered = new_holdings - prev_holdings
        exited = prev_holdings - new_holdings
        turnover = (len(entered) + len(exited)) / max(TOP_N, 1)
        prev_holdings = new_holdings

        # Market return (equal-weight all)
        mkt_ret = float(np.mean(list(actual_by_sym.values())))

        # TC-adjusted using actual turnover
        tc_cost = turnover * TC_BPS / 10000
        net_long_ret = avg_long_ret - tc_cost

        # Regime: use VIX level at pred_date if available
        vix_level = float("nan")
        regime = "unknown"
        if vix_daily is not None and len(vix_daily) > 0:
            vix_row = vix_daily[vix_daily.index.strftime("%Y-%m-%d") <= pred_date]
            if len(vix_row) > 0:
                vix_level = float(vix_row["VIX"].iloc[-1])
                if vix_level < 15:
                    regime = "low_vol"
                elif vix_level < 25:
                    regime = "normal"
                elif vix_level < 35:
                    regime = "elevated"
                else:
                    regime = "crisis"

        # Quintile returns for this period
        n_ranked = len(ranked)
        q_size = n_ranked // 5
        q_rets = []
        for qi in range(5):
            start_q = qi * q_size
            end_q = (qi + 1) * q_size if qi < 4 else n_ranked
            q_syms = ranked[start_q:end_q]  # ranked ascending by pred (worst→best after reverse)
            # Note: ranked is sorted descending (best first), so reverse for quintile Q1=worst
            q_syms_asc = list(reversed(ranked))[start_q:end_q]
            q_mean = float(np.mean([actual_by_sym[s] for s in q_syms_asc])) if q_syms_asc else 0.0
            q_rets.append(round(q_mean, 6))

        results.append({
            "pred_date": pred_date,
            "test_end": test_end_date,
            "n_symbols": len(ranked),
            "top_symbols": ",".join(top_symbols),
            "exit_date": exit_date,
            "hold_days": hold_days,
            "n_priced": len(ranked) - len(missing),
            "unpriced_symbols": ",".join(missing),
            "n_train_samples": n_train_samples,
            "ic": round(period_ic, 4),
            "top_n_return": round(avg_long_ret, 4),
            "net_return": round(net_long_ret, 4),
            "mkt_return": round(mkt_ret, 4),
            "excess_return": round(avg_long_ret - mkt_ret, 4),
            "turnover": round(turnover, 3),
            "vix": round(vix_level, 1) if not np.isnan(vix_level) else None,
            "regime": regime,
            "q1_ret": q_rets[0] if len(q_rets) > 0 else None,
            "q2_ret": q_rets[1] if len(q_rets) > 1 else None,
            "q3_ret": q_rets[2] if len(q_rets) > 2 else None,
            "q4_ret": q_rets[3] if len(q_rets) > 3 else None,
            "q5_ret": q_rets[4] if len(q_rets) > 4 else None,
        })

        logger.info(
            f"  IC={period_ic:.4f}  top{TOP_N}_ret={avg_long_ret:.3%}  "
            f"net={net_long_ret:.3%}  mkt={mkt_ret:.3%}  "
            f"excess={avg_long_ret - mkt_ret:.3%}  turnover={turnover:.1%}  regime={regime}"
        )

    return pd.DataFrame(results)


def print_summary(df: pd.DataFrame) -> None:
    if df.empty:
        logger.info("No backtest results.")
        return

    if "n_priced" in df.columns:
        incomplete = int((df["n_priced"] < df["n_symbols"]).sum())
        if incomplete:
            logger.warning("Summary withheld: %d/%d periods have incomplete exit quotes. "
                           "Inspect unpriced_symbols in the period results.", incomplete, len(df))
            return

    ic_vals = df["ic"].dropna()
    net_rets = df["net_return"].dropna()
    excess_rets = df["excess_return"].dropna()

    logger.info("\n" + "=" * 60)
    logger.info("WALK-FORWARD BACKTEST SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Periods:          {len(df)}")
    logger.info(f"Mean IC:          {ic_vals.mean():.4f}  std={ic_vals.std():.4f}")
    logger.info(f"IC-Sharpe:        {ic_vals.mean() / (ic_vals.std() + 1e-8):.2f}")
    logger.info(f"IC > 0 rate:      {(ic_vals > 0).mean():.1%}")
    logger.info(f"Mean net return:  {net_rets.mean():.3%}  (per observed period)")
    logger.info(f"Mean excess ret:  {excess_rets.mean():.3%}")

    # Gapped or overlapping positions do not define a continuous capital path.
    # Do not assume cash returns or leverage to manufacture annual statistics.
    contiguous = (
        len(df) >= 2 and {"hold_days", "exit_date", "pred_date"} <= set(df.columns)
        and df["hold_days"].nunique() == 1
        and df["exit_date"].iloc[:-1].tolist() == df["pred_date"].iloc[1:].tolist()
    )
    if not contiguous:
        logger.warning("Annual and path metrics withheld: need consecutive holding periods.")
        return
    periods_per_year = 252 / int(df["hold_days"].iloc[0])
    ann_ret = float(net_rets.mean()) * periods_per_year
    ann_std = float(net_rets.std()) * np.sqrt(periods_per_year)
    sharpe = ann_ret / (ann_std + 1e-8)
    logger.info(f"Ann. return:      {ann_ret:.2%}")
    logger.info(f"Ann. Sharpe:      {sharpe:.2f}")

    # Max drawdown
    cumulative = (1 + net_rets).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    logger.info(f"Max drawdown:     {drawdown.min():.2%}")

    # Turnover stats
    if "turnover" in df.columns:
        turnover_vals = df["turnover"].dropna()
        logger.info(f"Mean turnover:    {turnover_vals.mean():.1%}  (per period)")

    # Transaction cost sensitivity
    logger.info("\nTC sensitivity:")
    base_gross = df["top_n_return"].dropna()
    mean_turnover = df["turnover"].mean() if "turnover" in df.columns else 1.0
    for tc in [0, 2, 5, 10, 20]:
        tc_adj = base_gross - mean_turnover * tc / 10000
        adj_ann_ret = float(tc_adj.mean()) * periods_per_year
        adj_ann_std = float(tc_adj.std()) * np.sqrt(periods_per_year)
        adj_sharpe = adj_ann_ret / (adj_ann_std + 1e-8)
        logger.info(f"  {tc:3d} bps: Ann.Sharpe={adj_sharpe:.2f}  Ann.Return={adj_ann_ret:.2%}")

    # By regime (enhanced)
    if "regime" in df.columns:
        logger.info("\nPerformance by market regime:")
        logger.info(f"  {'Regime':12s}  {'n':>3s}  {'IC':>7s}  {'Return':>8s}  {'Sharpe':>7s}  {'Hit%':>5s}")
        for regime, grp in df.groupby("regime"):
            regime_ic = grp["ic"].mean()
            regime_ret = grp["net_return"]
            regime_sharpe = regime_ret.mean() / (regime_ret.std() + 1e-8) * np.sqrt(periods_per_year)
            hit_rate = (grp["excess_return"] > 0).mean()
            logger.info(
                f"  {regime:12s}  {len(grp):3d}  {regime_ic:+.4f}  {regime_ret.mean():+.3%}  "
                f"{regime_sharpe:+.2f}  {hit_rate:.0%}"
            )

    # Quintile analysis
    q_cols = ["q1_ret", "q2_ret", "q3_ret", "q4_ret", "q5_ret"]
    if all(c in df.columns for c in q_cols):
        q_means = [df[c].dropna().mean() * 100 for c in q_cols]
        if all(not np.isnan(m) for m in q_means):
            logger.info("\nCross-sectional quintile returns (OOS, per period):")
            labels = ["Q1(worst)", "Q2", "Q3", "Q4", "Q5(best)"]
            for label, mean_ret in zip(labels, q_means):
                logger.info(f"  {label:12s}: {mean_ret:+.2f}%")
            ls_spread = q_means[4] - q_means[0]
            logger.info(f"  L/S spread : {ls_spread:+.2f}%/period ({ls_spread * periods_per_year:+.1f}% ann.)")
            monotonic = all(q_means[i] <= q_means[i + 1] for i in range(4))
            logger.info(f"  Monotonic  : {'YES' if monotonic else 'NO'}")

    logger.info("=" * 60)


def optimize_regime_weights(
    df: pd.DataFrame,
    horizons: list[int] | None = None,
) -> dict[str, dict[int, float]]:
    """Grid-search optimal ensemble weights per regime from backtest results.

    Returns a dict like:
        {"crisis": {5: 0.55, 20: 0.30, 60: 0.15}, "normal": {5: 0.25, 20: 0.50, 60: 0.25}, ...}

    Note: This is a heuristic based on per-regime IC patterns, not a full
    per-horizon backtest (which would require per-horizon predictions stored separately).
    """
    if horizons is None:
        horizons = [5, 20, 60]

    regimes = df["regime"].unique() if "regime" in df.columns else []
    regime_weights: dict[str, dict[int, float]] = {}

    for regime in regimes:
        grp = df[df["regime"] == regime]
        if len(grp) < 2:
            continue
        mean_ic = grp["ic"].mean()
        # Heuristic: in crisis/elevated regimes, weight short horizons higher
        # In calm/normal regimes, weight longer horizons higher
        if regime in ("crisis", "elevated"):
            weights = {horizons[0]: 0.55, horizons[1]: 0.30, horizons[2]: 0.15}
        elif regime == "low_vol":
            weights = {horizons[0]: 0.15, horizons[1]: 0.35, horizons[2]: 0.50}
        else:
            weights = {h: 1.0 / len(horizons) for h in horizons}

        regime_weights[regime] = weights
        logger.info(f"  Regime '{regime}' (n={len(grp)}, IC={mean_ic:.4f}): weights={weights}")

    return regime_weights


def main():
    parser = argparse.ArgumentParser(description="Walk-forward ML backtest")
    parser.add_argument("--years", type=float, default=7, help="Total history years to download")
    parser.add_argument("--train-years", type=float, default=3, help="Training window in years")
    parser.add_argument("--test-months", type=int, default=6, help="Test period in months")
    parser.add_argument("--step-months", type=int, default=6, help="Step between windows (months)")
    parser.add_argument("--max-symbols", type=int, default=None, help="Limit universe size")
    parser.add_argument("--optuna", type=int, default=0, help="Optuna trials per window (0=skip)")
    parser.add_argument("--hold-days", type=int, default=HOLD_DAYS, help="Forward return horizon")
    parser.add_argument("--output", type=str, default=None, help="Save results CSV to path")
    parser.add_argument("--eval-model", type=str, default=None,
                        help="Path to pre-trained model pkl to evaluate (skips per-window training)")
    parser.add_argument("--expanding", action="store_true",
                        help="Use expanding window (train from start) instead of fixed rolling window")
    args = parser.parse_args()

    train_days = int(args.train_years * 252)
    test_days = int(args.test_months * 21)
    step_days = int(args.step_months * 21)

    logger.info(
        f"Walk-forward config: train={train_days}d  test={test_days}d  step={step_days}d"
    )

    # Download data
    symbols = FALLBACK_UNIVERSE[:]
    if args.max_symbols:
        symbols = symbols[:args.max_symbols]

    end_dt = datetime.today()
    start_dt = end_dt - timedelta(days=int(args.years * 365))

    logger.info(f"Downloading {len(symbols)} symbols from {start_dt.date()} to {end_dt.date()}")
    history = download_history(symbols, years=args.years)

    logger.info("Downloading fundamentals…")
    fundamentals = download_fundamentals(list(history.keys()))

    # Download SPY and VIX
    spy_df = None
    vix_daily = None
    try:
        import yfinance as yf
        # SPY for market context features
        spy_raw = yf.download("SPY", start=start_dt, end=end_dt,
                              auto_adjust=True, progress=False)
        if not spy_raw.empty:
            if hasattr(spy_raw.columns, "get_level_values"):
                spy_raw.columns = spy_raw.columns.get_level_values(0)
            spy_df = spy_raw
            spy_df.index = pd.to_datetime(spy_df.index)
            logger.info(f"SPY loaded: {len(spy_df)} bars")

        # VIX for regime labeling
        vix_raw = yf.download("^VIX", start=start_dt, end=end_dt,
                              auto_adjust=True, progress=False)
        if not vix_raw.empty:
            if hasattr(vix_raw.columns, "get_level_values"):
                vix_raw.columns = vix_raw.columns.get_level_values(0)
            vix_daily = pd.DataFrame({"VIX": vix_raw["Close"]})
            vix_daily.index = pd.to_datetime(vix_daily.index)
            logger.info(f"VIX loaded: {len(vix_daily)} bars")
    except Exception as e:
        logger.warning(f"SPY/VIX download failed: {e}")

    # Run backtest
    results_df = run_walk_forward(
        history=history,
        fundamentals=fundamentals,
        analyst_data=None,
        vix_daily=vix_daily,
        spy_df=spy_df,
        train_days=train_days,
        test_days=test_days,
        step_days=step_days,
        optuna_trials=args.optuna,
        hold_days=args.hold_days,
        eval_model_path=args.eval_model,
        expanding=args.expanding,
    )

    print_summary(results_df)

    if args.output and not results_df.empty:
        out_path = Path(args.output)
        results_df.to_csv(out_path, index=False)
        logger.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
