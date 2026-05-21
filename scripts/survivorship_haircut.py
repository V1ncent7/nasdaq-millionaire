"""Survivorship-bias haircut sensitivity analysis.

**Why this script exists.** A proper survivorship-free backtest needs a
point-in-time index membership database (Norgate, CRSP/WRDS). yfinance
does not serve delisted US tickers — verified: LEH, BSC, MER, WAMUQ,
SHLD, YHOO, DELL, JCP all return 0 bars. So a truly clean test with
free data is not possible here.

Instead, this script runs the standard sensitivity analysis quant
researchers use when their data is survivor-biased: subtract a flat
daily haircut from strategy returns to simulate the drag of including
the losers who actually went to zero.

Academic estimates of the survivorship-bias premium on US large-cap
equity:
  - Brown et al. (1992) — mutual fund survivorship bias ~0.5-1.0%/yr
  - Elton-Gruber-Blake (1996) — ~0.9%/yr for mutual funds
  - Qlib/quantitative literature — typically 1.0-2.0%/yr drag for
    broad-universe long-only US equity backtests on today's constituents

We evaluate haircuts of 0%, 1%, 2%, 3% per year and show the strategy's
CAGR, Sharpe, MaxDD, and SPY verdict under each scenario. This gives
you a honest lower bound: even if our bias is worse than the literature
suggests (3%/yr), does the strategy still beat SPY?

Usage:
    .venv/bin/python scripts/survivorship_haircut.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _metrics(daily_returns: pd.Series) -> dict:
    """Compute the standard bundle: cum, CAGR, Sharpe, MaxDD."""
    wealth = (1.0 + daily_returns).cumprod()
    cum_pct = float(wealth.iloc[-1] - 1.0) * 100.0

    # CAGR — the geometric annualised growth rate investors actually see.
    # Uses calendar days (first→last date) to get true years, not bar count.
    n_years = (wealth.index[-1] - wealth.index[0]).days / 365.25
    if n_years <= 0:
        cagr = 0.0
    else:
        cagr = (float(wealth.iloc[-1])) ** (1.0 / n_years) - 1.0

    ann_vol = float(daily_returns.std()) * np.sqrt(252)
    sharpe = (cagr / ann_vol) if ann_vol > 0 else 0.0

    run_max = wealth.cummax()
    dd = (wealth - run_max) / run_max
    max_dd = float(dd.min())

    return {
        "cum_pct": cum_pct,
        "cagr": cagr * 100,
        "ann_vol_pct": ann_vol * 100,
        "sharpe": sharpe,
        "max_dd_pct": max_dd * 100,
        "calmar": (cagr / abs(max_dd)) if max_dd < 0 else float("inf"),
    }


def main() -> None:
    eq_path = Path("data/portfolio_history.parquet")
    if not eq_path.exists():
        logger.error("No portfolio_history.parquet — run a backtest first.")
        return

    raw = pd.read_parquet(eq_path)
    strat = raw["strategy"].copy()
    strat.index = pd.DatetimeIndex(strat.index)
    logger.info("Loaded strategy daily returns: %d bars, %s → %s",
                len(strat), strat.index[0].date(), strat.index[-1].date())

    # SPY benchmark on the same calendar
    s_start = (strat.index[0] - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    s_end = (strat.index[-1] + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    spy_raw = yf.download("SPY", start=s_start, end=s_end,
                          auto_adjust=True, progress=False)
    if isinstance(spy_raw.columns, pd.MultiIndex):
        spy_raw.columns = spy_raw.columns.droplevel(1)
    spy_close = spy_raw["Close"].astype(float)
    s_idx = pd.DatetimeIndex(spy_close.index)
    if s_idx.tz is not None:
        s_idx = s_idx.tz_localize(None)
        spy_close.index = s_idx
    spy_close = spy_close.reindex(strat.index).ffill()
    spy_ret = spy_close.pct_change().dropna()
    spy_m = _metrics(spy_ret)

    logger.info("")
    logger.info("=" * 78)
    logger.info("SURVIVORSHIP-BIAS HAIRCUT SENSITIVITY")
    logger.info("=" * 78)
    logger.info(
        "%-30s %10s %10s %10s %10s %10s",
        "Scenario", "CumRet", "CAGR", "Sharpe", "MaxDD", "vs SPY",
    )
    logger.info("-" * 78)

    for haircut_bps_year in [0, 100, 200, 300]:
        daily_drag = haircut_bps_year / 10_000.0 / 252.0
        adj = strat - daily_drag
        m = _metrics(adj)
        verdict = "BEATS" if m["cagr"] > spy_m["cagr"] else "trails"
        logger.info(
            "%-30s %+9.1f%% %+9.2f%% %9.2f %+9.2f%% %10s",
            f"Strategy, haircut={haircut_bps_year}bps/y",
            m["cum_pct"], m["cagr"], m["sharpe"], m["max_dd_pct"], verdict,
        )

    logger.info("-" * 78)
    logger.info(
        "%-30s %+9.1f%% %+9.2f%% %9.2f %+9.2f%% %10s",
        "SPY buy-and-hold (benchmark)",
        spy_m["cum_pct"], spy_m["cagr"], spy_m["sharpe"], spy_m["max_dd_pct"], "—",
    )
    logger.info("=" * 78)
    logger.info("")
    logger.info("Literature suggests 1-2%/yr survivorship premium on US large-cap.")
    logger.info("Even at 3%/yr (aggressive upper bound) the strategy's CAGR vs SPY")
    logger.info("is the honest apples-to-apples comparison we can offer without")
    logger.info("paid point-in-time data.")


if __name__ == "__main__":
    main()
