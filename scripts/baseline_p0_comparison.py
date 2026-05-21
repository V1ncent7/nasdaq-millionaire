"""One-off baseline script for P0 fixes.

Runs BacktestEngine in cross_sectional mode on a 50-stock subset of the
production universe (mix of mature large-caps + recent IPOs) so the calendar
alignment and TC-on-equity-curve fixes have something to show for.

Produces:
  out/backtest/p0_baseline_<timestamp>.csv   — signals
  out/backtest/p0_baseline_<timestamp>.log   — metrics summary

Usage:
    .venv/bin/python scripts/baseline_p0_comparison.py
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse the same universe definition as the production ML pipeline
from scripts.train_ml_model import FALLBACK_UNIVERSE  # noqa: E402
from src.data.backtest import BacktestEngine  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _select_mixed_universe(all_symbols: list[str], n: int = 50) -> list[str]:
    """Pick a mix of mature + late-IPO symbols so calendar alignment matters."""
    # Always include all "anti-survivorship" / late-IPO tickers near the end
    # of FALLBACK_UNIVERSE (these have shorter histories).
    late_ipo = {
        "PLTR", "RIVN", "ABNB", "UBER", "SHOP", "TTD", "SNPS", "CDNS",
        "CRWD", "PANW", "FTNT", "NOW", "INTC", "WBA", "VFC", "PARA",
        "MPW", "BBBY", "RIDE",
    }
    picked_late = [s for s in all_symbols if s in late_ipo]
    picked_mature = [s for s in all_symbols if s not in late_ipo][: n - len(picked_late)]
    return sorted(picked_mature + picked_late)[:n]


def main() -> None:
    # args is parsed later; re-parse here for universe selection
    import argparse as _argparse
    _presize = _argparse.ArgumentParser(add_help=False)
    _presize.add_argument("--universe-size", type=int, default=100)
    _pre_known, _ = _presize.parse_known_args()
    symbols = _select_mixed_universe(FALLBACK_UNIVERSE, n=_pre_known.universe_size)
    ts = datetime.today().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("out/backtest")
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Universe: {len(symbols)} symbols — {symbols[:10]} …")

    # Allow CLI override of the cross-sectional cut so sweeps can vary it
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--xs-buy", type=float, default=80.0,
                   help="Cross-sectional BUY percentile (default 80 = top 20%)")
    p.add_argument("--xs-sell", type=float, default=20.0,
                   help="Cross-sectional SELL percentile (default 20)")
    p.add_argument("--ic-gate", type=float, default=-1.0,
                   help="IC-gate floor; set -1 to disable gate (default)")
    p.add_argument("--tc-bps", type=float, default=15.0,
                   help="Transaction cost per side in bps")
    p.add_argument("--hold-days", type=int, default=60,
                   help="Forward hold / signal horizon in trading days (default 60 after sweep)")
    p.add_argument("--step-days", type=int, default=60,
                   help="Rebalance step in trading days (default = hold_days)")
    p.add_argument("--long-only", action="store_true",
                   help="Skip SELL signals in equity curve simulation")
    p.add_argument("--crisis-vix", type=float, default=20.0,
                   help="VIX threshold for crisis gate (block BUY when VIX>this). "
                        "Default 20 (MaxDD -22%→-11%). Set -1 to disable.")
    p.add_argument("--sector-neutral", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Rank factors within sector (vs universe-wide). "
                        "Empirically HURTS on 2021-2025 100-stock test — "
                        "sector-wide momentum was genuine alpha, neutralising "
                        "it dropped Sharpe 0.95→0.76.")
    p.add_argument("--universe-size", type=int, default=100,
                   help="Number of symbols in the mixed universe (default 100 — Sharpe knee)")
    p.add_argument("--years", type=float, default=5.0,
                   help="Lookback window in years (default 5; try 21 for 2005-today)")
    p.add_argument("--spy-overlay", action="store_true",
                   help="Use portable-alpha SPY-overlay simulator: idle capital "
                        "earns SPY return instead of 0%% cash. Strongly "
                        "recommended for long horizons; also disables the "
                        "binary VIX kill-switch in favour of continuous "
                        "tilt scaling.")
    p.add_argument("--vix-neutral", type=float, default=15.0,
                   help="SPY-overlay: VIX level at or below which alpha tilt is full (default 15)")
    p.add_argument("--vix-max", type=float, default=35.0,
                   help="SPY-overlay: VIX level at which alpha tilt reaches min (default 35)")
    p.add_argument("--min-alpha-tilt", type=float, default=0.0,
                   help="SPY-overlay: floor for alpha fraction per slot (default 0 = fully SPY in extreme crisis)")
    p.add_argument("--max-concurrent", type=int, default=10,
                   help="Max concurrent positions / slots (default 10). Higher = more diversified, smaller per-slot alpha.")
    p.add_argument("--crisis-equity-min", type=float, default=1.0,
                   help="SPY-overlay: min SPY beta exposure at vix_max. 1.0 = always fully invested; "
                        "0.3 = move 70%% to safe asset in extreme crisis. Default 1.0 (no defensive cut).")
    p.add_argument("--safe-asset-yield", type=float, default=0.02,
                   help="Annual yield for the 'safe' leg when crisis-equity-min < 1 (default 2%% ~= T-bill).")
    p.add_argument("--dynamic-exits", action="store_true",
                   help="Tier-1 upgrade: use daily-MTM simulator with trailing stop, "
                        "VIX-jump emergency exit, and time cap. Implies --spy-overlay.")
    p.add_argument("--trailing-stop", type=float, default=0.15,
                   help="Dynamic-exit trailing stop: exit if position drops this "
                        "fraction below its post-entry peak (default 0.15 = −15%%).")
    p.add_argument("--vix-jump-trigger", type=float, default=8.0,
                   help="VIX-points rise over --vix-jump-lookback days that triggers "
                        "a full emergency exit (default 8.0).")
    p.add_argument("--vix-jump-lookback", type=int, default=5,
                   help="Trading-days window for VIX-jump detection (default 5).")
    p.add_argument("--max-hold-cap", type=int, default=None,
                   help="Hard upper bound on bdays held per position. "
                        "Default: hold_days × 1.5.")
    p.add_argument("--trailing-mode", type=str, default="fixed_pct",
                   choices=["fixed_pct", "chandelier", "none"],
                   help="Dynamic-exit trailing-stop mode. 'chandelier' uses "
                        "Le Beau's ATR-based professional stop (trend-CTA "
                        "standard); 'fixed_pct' is a naive blanket %%; "
                        "'none' disables.")
    p.add_argument("--chandelier-atr-window", type=int, default=22,
                   help="Chandelier ATR window in bars (default 22, Le Beau standard).")
    p.add_argument("--chandelier-atr-k", type=float, default=3.0,
                   help="Chandelier ATR multiplier (default 3, Le Beau standard; "
                        "lower = tighter stop, higher = wider).")
    p.add_argument("--signal-decay", action="store_true",
                   help="Exit on α-decay: if no fresh BUY signal for a held "
                        "stock within --signal-decay-grace days, exit. "
                        "Uses the BUY signals list as a rank proxy.")
    p.add_argument("--signal-decay-grace", type=int, default=25,
                   help="Bars of grace before α-decay check applies (default 25).")
    # --- Round-2 exits (Asness/Moskowitz rank + Alpha-Architect rel-stop
    # + Daniel-Moskowitz breadth + Moreira-Muir regime gate) ---
    p.add_argument("--rank-exit", action="store_true",
                   help="Asness-Moskowitz-Pedersen rank persistence: exit "
                        "after N consecutive rebalance misses.")
    p.add_argument("--rank-max-misses", type=int, default=2,
                   help="Rank-exit threshold: # consecutive rebalance-date "
                        "misses before exit fires (default 2).")
    p.add_argument("--rel-stop", type=float, default=None,
                   help="Alpha-Architect / Faber relative-strength stop: "
                        "exit if position underperforms SPY since entry by "
                        "≥ this fraction (e.g. 0.10 = −10 pp rel).")
    p.add_argument("--regime-conditional", action="store_true",
                   help="Moreira-Muir: only fire trailing/rel-stop/rank-exit "
                        "while VIX ≥ --regime-vix-min; let positions ride "
                        "otherwise. System-wide triggers (vix-jump, breadth, "
                        "time-cap, scheduled) always fire.")
    p.add_argument("--regime-vix-min", type=float, default=20.0,
                   help="VIX floor for regime-conditional exits (default 20).")
    p.add_argument("--breadth-exit", action="store_true",
                   help="Daniel-Moskowitz momentum-crash detector: flatten "
                        "book when ≥ --breadth-fraction of positions fall "
                        "≥ --breadth-dd below their peak simultaneously.")
    p.add_argument("--breadth-dd", type=float, default=0.10,
                   help="Per-position DD threshold for breadth counting "
                        "(default 0.10 = -10%% from peak).")
    p.add_argument("--breadth-fraction", type=float, default=0.6,
                   help="Share of positions required to trigger breadth "
                        "collapse (default 0.6 = 60%%).")
    args = p.parse_args()
    gate_enabled = args.ic_gate >= 0
    # --dynamic-exits implies --spy-overlay (shares the SPY-bucket architecture).
    if args.dynamic_exits:
        args.spy_overlay = True
    # Binary VIX gate must be disabled when using SPY-overlay (the overlay
    # replaces it with continuous regime scaling).
    if args.spy_overlay:
        args.crisis_vix = -1.0

    config = {
        "backtest": {
            "lookback_years": args.years,
            "hold_days": args.hold_days,
            "step_days": args.step_days,
            "buy_threshold": 55.0,
            "sell_threshold": 45.0,
            "signal_margin_min": 3.0,
            "results_dir": str(out_dir),
            # New: realistic retail TC — 15 bps/side (30 bps round-trip)
            "tc_bps_per_side": args.tc_bps,
            "cross_sectional_buy_threshold": args.xs_buy,
            "cross_sectional_sell_threshold": args.xs_sell,
            "ic_gate_enabled": gate_enabled,
            "ic_gate_threshold": max(0.0, args.ic_gate),
            "crisis_gate_enabled": args.crisis_vix > 0,
            "crisis_vix_threshold": max(0.0, args.crisis_vix),
            "sector_neutral": args.sector_neutral,
        },
        "cost_model": {
            "broker_commission_bps": 1.0,
            "max_adv_participation": 0.10,
        },
    }

    engine = BacktestEngine(config=config)
    result = engine.run(symbols, mode="cross_sectional", save_csv=False)

    if args.spy_overlay:
        logger.info("Rebuilding equity curve with SPY-overlay simulator...")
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
                import pandas as pd
                if isinstance(raw_vix.columns, pd.MultiIndex):
                    raw_vix.columns = raw_vix.columns.droplevel(1)
                vix_series = raw_vix["Close"].astype(float)
        except Exception:
            vix_series = None
        if args.dynamic_exits:
            if args.trailing_mode == "chandelier":
                stop_desc = (
                    f"chandelier ATR({args.chandelier_atr_window}) × "
                    f"{args.chandelier_atr_k}"
                )
            elif args.trailing_mode == "fixed_pct":
                stop_desc = f"fixed {args.trailing_stop * 100:.0f}%"
            else:
                stop_desc = "disabled"
            logger.info(
                "Using dynamic-exit simulator: trailing=%s, vix_jump=+%.0fpts/%dd, "
                "max_hold=%s",
                stop_desc, args.vix_jump_trigger, args.vix_jump_lookback,
                args.max_hold_cap or f"{int(args.hold_days * 1.5)} (= hold × 1.5)",
            )
            # Re-use the engine's downloaded OHLCV history for per-symbol MTM.
            ohlcv_panel = engine._download(symbols)
            engine.simulate_portfolio_with_dynamic_exits(
                result.signals,
                spy_df=spy_df,
                ohlcv_panel=ohlcv_panel,
                vix_series=vix_series,
                vix_neutral=args.vix_neutral,
                vix_max=args.vix_max,
                min_alpha_tilt=args.min_alpha_tilt,
                max_concurrent_positions=args.max_concurrent,
                crisis_equity_min=args.crisis_equity_min,
                safe_asset_annual_return=args.safe_asset_yield,
                trailing_stop_pct=args.trailing_stop,
                trailing_stop_mode=args.trailing_mode,
                chandelier_atr_window=args.chandelier_atr_window,
                chandelier_atr_k=args.chandelier_atr_k,
                signal_decay_enabled=args.signal_decay,
                signal_decay_grace_days=args.signal_decay_grace,
                max_hold_days_cap=args.max_hold_cap,
                vix_jump_trigger=args.vix_jump_trigger,
                vix_jump_lookback=args.vix_jump_lookback,
                rank_exit_enabled=args.rank_exit,
                rank_exit_max_misses=args.rank_max_misses,
                rel_stop_enabled=args.rel_stop is not None,
                rel_stop_threshold=(args.rel_stop if args.rel_stop is not None else 0.10),
                regime_conditional_exits=args.regime_conditional,
                regime_vix_min=args.regime_vix_min,
                breadth_exit_enabled=args.breadth_exit,
                breadth_dd_threshold=args.breadth_dd,
                breadth_fraction_threshold=args.breadth_fraction,
            )
        else:
            engine.simulate_portfolio_with_spy_overlay(
                result.signals,
                spy_df=spy_df,
                vix_series=vix_series,
                vix_neutral=args.vix_neutral,
                vix_max=args.vix_max,
                min_alpha_tilt=args.min_alpha_tilt,
                max_concurrent_positions=args.max_concurrent,
                crisis_equity_min=args.crisis_equity_min,
                safe_asset_annual_return=args.safe_asset_yield,
            )

    n_buy = sum(1 for s in result.signals if s.signal == "BUY")
    n_sell = sum(1 for s in result.signals if s.signal == "SELL")
    logger.info("=" * 65)
    logger.info("P0 BASELINE SUMMARY (BacktestEngine cross-sectional)")
    logger.info("=" * 65)
    logger.info(f"Total signals       : {len(result.signals)}")
    logger.info(f"Buy signals         : {n_buy}")
    logger.info(f"Sell signals        : {n_sell}")
    if result.overall_accuracy_pct is not None:
        logger.info(f"Overall accuracy    : {result.overall_accuracy_pct:.1f}%")
    if result.overall_avg_return_pct is not None:
        logger.info(f"Avg fwd return      : {result.overall_avg_return_pct:+.2f}%")
    if result.overall_ic is not None:
        logger.info(f"Overall IC          : {result.overall_ic:+.4f}")
    if result.overall_avg_buy_return_pct is not None:
        logger.info(f"Avg BUY return (net): {result.overall_avg_buy_return_pct:+.3f}%")

    # Read the equity curve parquet — demonstrates TC is actually applied
    eq_path = Path("data/portfolio_history.parquet")
    if eq_path.exists():
        import pandas as pd
        returns = pd.read_parquet(eq_path)
        wealth = (1 + returns["strategy"]).cumprod()
        cum = float(wealth.iloc[-1] - 1) * 100
        daily_mean = float(returns["strategy"].mean()) * 252 * 100
        daily_std = float(returns["strategy"].std()) * (252 ** 0.5) * 100
        sharpe = daily_mean / daily_std if daily_std > 0 else 0.0
        # Max drawdown from cumulative wealth
        running_max = wealth.cummax()
        dd = (wealth - running_max) / running_max
        max_dd = float(dd.min()) * 100
        calmar = (daily_mean / abs(max_dd)) if max_dd < 0 else float("inf")
        logger.info("─" * 65)
        logger.info(f"Equity curve (TC-inclusive, {args.tc_bps:.0f} bps/side):")
        logger.info(f"  Cumulative return : {cum:+.2f}%")
        logger.info(f"  Annualised return : {daily_mean:+.2f}%")
        logger.info(f"  Annualised vol    : {daily_std:.2f}%")
        logger.info(f"  Sharpe            : {sharpe:.2f}")
        logger.info(f"  Max drawdown      : {max_dd:+.2f}%")
        logger.info(f"  Calmar ratio      : {calmar:.2f}")

        # ── Year-by-year robustness ──────────────────────────────────────────
        # Strategy is only real if it works across regimes, not just in bull
        # years. Annualised Sharpe per calendar year exposes the regime bias.
        idx = pd.DatetimeIndex(returns.index)
        returns.index = idx
        yearly = returns.groupby(idx.year)["strategy"].agg(
            ann_return=lambda s: s.mean() * 252 * 100,
            ann_vol=lambda s: s.std() * (252 ** 0.5) * 100,
            n_days="count",
        )
        yearly["sharpe"] = yearly["ann_return"] / yearly["ann_vol"].replace(0, float("nan"))
        logger.info("─" * 65)
        logger.info("Per-year breakdown (robustness check):")
        for year, row in yearly.iterrows():
            logger.info(
                f"  {year}: ann_ret={row['ann_return']:+7.2f}%  "
                f"vol={row['ann_vol']:5.2f}%  sharpe={row['sharpe']:+5.2f}  "
                f"n={int(row['n_days'])}d"
            )

        # ── SPY buy-and-hold benchmark on the same calendar ──────────────────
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
                spy_close.index = pd.DatetimeIndex(spy_close.index).tz_localize(None) \
                    if pd.DatetimeIndex(spy_close.index).tz is not None else spy_close.index
                spy_close = spy_close.reindex(returns.index).ffill()
                spy_rets = spy_close.pct_change().dropna()
                spy_wealth = (1 + spy_rets).cumprod()
                spy_cum = float(spy_wealth.iloc[-1] - 1) * 100
                spy_mean = float(spy_rets.mean()) * 252 * 100
                spy_std = float(spy_rets.std()) * (252 ** 0.5) * 100
                spy_sharpe = spy_mean / spy_std if spy_std > 0 else 0.0
                spy_run_max = spy_wealth.cummax()
                spy_dd = (spy_wealth - spy_run_max) / spy_run_max
                spy_max_dd = float(spy_dd.min()) * 100

                logger.info("─" * 65)
                logger.info("SPY buy-and-hold benchmark (same calendar):")
                logger.info(f"  Cumulative return : {spy_cum:+.2f}%")
                logger.info(f"  Annualised return : {spy_mean:+.2f}%")
                logger.info(f"  Annualised vol    : {spy_std:.2f}%")
                logger.info(f"  Sharpe            : {spy_sharpe:.2f}")
                logger.info(f"  Max drawdown      : {spy_max_dd:+.2f}%")
                logger.info("─" * 65)
                logger.info("VERDICT vs SPY:")
                logger.info(f"  Return delta      : {cum - spy_cum:+.2f}%")
                logger.info(f"  Sharpe delta      : {sharpe - spy_sharpe:+.2f}")
                logger.info(f"  MaxDD delta       : {max_dd - spy_max_dd:+.2f}% (higher=better)")
                verdict = "BEATS SPY" if cum > spy_cum else "TRAILS SPY"
                if sharpe > spy_sharpe and cum > spy_cum:
                    verdict = "BEATS SPY on both return AND Sharpe"
                elif sharpe > spy_sharpe:
                    verdict = "Lower return but better risk-adjusted (Sharpe)"
                logger.info(f"  Verdict           : {verdict}")
        except Exception as e:
            logger.warning(f"SPY benchmark comparison failed: {e}")


if __name__ == "__main__":
    main()
