"""IC test for intraday-derived factors computable from daily OHLCV.

No new data source needed — daily OHLCV already encodes Open, High, Low, Close,
so we can decompose overnight vs intraday returns and compute bar-shape factors.

Hypotheses (literature):
  • overnight_N  — cumulative overnight return (prev_close → open) over N days.
    Lou-Polk-Skouras 2019 show overnight returns carry persistent cross-
    sectional alpha (institutional flow). Positive IC expected.
  • intraday_N   — cumulative intraday return (open → close) over N days.
    Intraday window is more retail-driven; signal often weaker or mean-
    reverting.
  • clv_N        — mean Close Location Value = (close - low) / (high - low)
    over N days. Values near 1 mean price closes near day's high (bullish
    positioning); near 0 means near low.
  • hl_range_N   — mean (high - low) / close over N days. Intraday vol
    proxy; high values = choppy price action = momentum weaker.
  • amihud_N     — mean |daily_return| / (close * volume). Illiquidity
    premium (Amihud 2002).
  • gap_persist_N — fraction of days where overnight and intraday returns
    agree in sign. Days they agree = trend days; disagree = reversal days.

IC measured against 60-day forward return on 50 mixed-age stocks over 5y.
Verdict thresholds:
  KEEP     : |MeanIC| ≥ 0.03 AND PosRate ≥ 55%
  MARGINAL : |MeanIC| ≥ 0.02
  DROP     : else
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_ml_model import FALLBACK_UNIVERSE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _select_mixed(all_symbols: list[str], n: int = 50) -> list[str]:
    late_ipo = {
        "PLTR", "RIVN", "ABNB", "UBER", "SHOP", "TTD", "SNPS", "CDNS",
        "CRWD", "PANW", "FTNT", "NOW", "INTC", "WBA", "VFC", "PARA",
        "MPW", "BBBY", "RIDE",
    }
    late = [s for s in all_symbols if s in late_ipo]
    mature = [s for s in all_symbols if s not in late_ipo][: n - len(late)]
    return sorted(mature + late)[:n]


# ── Intraday-derived factor computation ────────────────────────────────────

def _slice_bars(df: pd.DataFrame, n: int):
    """Return (o, h, lo, c, v, prev_c) arrays for the last n complete bars."""
    if df is None or len(df) < n + 2:
        return None
    tail = df.iloc[-(n + 1):-1]
    return (
        tail["Open"].astype(float).values,
        tail["High"].astype(float).values,
        tail["Low"].astype(float).values,
        tail["Close"].astype(float).values,
        tail["Volume"].astype(float).values,
        df["Close"].astype(float).iloc[-(n + 2):-2].values,
    )


def _nanmean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def compute_intraday_factors(df: pd.DataFrame, n: int = 20) -> dict[str, float]:
    """All factors computed on the last `n` bars of df (excluding the current bar).

    Returns factor dict with window-qualified names (e.g. intraday_10/20/40/60,
    hl_range_20/40/60). Empty dict when history is insufficient.
    """
    out: dict[str, float] = {}
    for win in (10, 20, 40, 60):
        arrs = _slice_bars(df, win)
        if arrs is None:
            continue
        o, h, lo, c, v, prev_c = arrs
        if len(prev_c) != win or len(c) != win:
            continue
        o_safe = np.where(o > 0, o, np.nan)
        c_safe = np.where(c > 0, c, np.nan)
        prev_c_safe = np.where(prev_c > 0, prev_c, np.nan)
        range_safe = np.where((h - lo) > 0, (h - lo), np.nan)

        overnight_ret = (o_safe - prev_c_safe) / prev_c_safe
        intraday_ret = (c_safe - o_safe) / o_safe
        daily_ret = (c_safe - prev_c_safe) / prev_c_safe
        clv = (c - lo) / range_safe
        hl_range_pct = (h - lo) / c_safe
        amihud = np.abs(daily_ret) / (c_safe * v + 1e-9)
        gap_agree = np.sign(overnight_ret) == np.sign(intraday_ret)

        out[f"intraday_{win}"] = _nanmean(intraday_ret) * win
        out[f"hl_range_{win}"] = _nanmean(hl_range_pct)
        if win == 20:
            out["overnight_20"] = _nanmean(overnight_ret) * win
            out["clv_20"] = _nanmean(clv)
            out["amihud_20"] = _nanmean(amihud)
            out["gap_persist_20"] = (
                float(np.mean(gap_agree.astype(float)))
                if np.isfinite(overnight_ret).any()
                else float("nan")
            )
    return out


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    symbols = _select_mixed(FALLBACK_UNIVERSE, n=50)
    logger.info(f"Downloading OHLCV for {len(symbols)} symbols...")

    import yfinance as yf
    end = datetime.today()
    start = end - timedelta(days=int(5.5 * 365))
    ohlcv = yf.download(
        symbols,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True, progress=False, threads=False,
    )
    # Restructure to {symbol: df}
    panel: dict[str, pd.DataFrame] = {}
    if isinstance(ohlcv.columns, pd.MultiIndex):
        for sym in symbols:
            try:
                sub = ohlcv.xs(sym, axis=1, level=1).dropna(how="all")
                if len(sub) >= 300:
                    panel[sym] = sub
            except Exception:
                pass
    logger.info(f"Usable OHLCV: {len(panel)} / {len(symbols)} symbols")

    # Common calendar (intersection of all symbols' dates)
    if not panel:
        logger.error("No OHLCV data; aborting")
        return
    common = sorted(set.intersection(*[set(df.index) for df in panel.values()]))
    if len(common) < 300:
        logger.error(f"Common calendar too short ({len(common)} bars)")
        return

    # Evaluation: rebalance every 60 days. At each date, compute each factor
    # for every symbol, rank cross-sectionally, correlate with 60d fwd return.
    hold = 60
    step = 60
    factor_names = [
        "overnight_20", "intraday_20", "clv_20",
        "hl_range_20", "amihud_20", "gap_persist_20",
        # Extra windows to probe intraday momentum horizon
        "intraday_10", "intraday_40", "intraday_60",
        "hl_range_10", "hl_range_40", "hl_range_60",
    ]
    ic_by_factor: dict[str, list[float]] = {f: [] for f in factor_names}

    start_idx = 252
    for i in range(start_idx, len(common) - hold, step):
        cur_date = common[i]
        fwd_date = common[i + hold]

        # Compute all factors for all symbols at cur_date
        raw_by_factor: dict[str, dict[str, float]] = {f: {} for f in factor_names}
        fwd_rets: dict[str, float] = {}
        for sym, df in panel.items():
            # Truncate to <= cur_date
            df_up = df.loc[:cur_date]
            if len(df_up) < 120:
                continue
            factors = compute_intraday_factors(df_up, n=20)
            if not factors:
                continue
            for f, v in factors.items():
                if np.isfinite(v):
                    raw_by_factor[f][sym] = v
            # Forward return
            try:
                c_now = float(df.loc[cur_date, "Close"])
                c_fwd = float(df.loc[fwd_date, "Close"])
                if np.isfinite(c_now) and np.isfinite(c_fwd) and c_now > 0:
                    fwd_rets[sym] = (c_fwd - c_now) / c_now
            except Exception:
                pass

        # Rank each factor and compute IC vs fwd_rets
        for f in factor_names:
            common_syms = sorted(set(raw_by_factor[f].keys()) & set(fwd_rets.keys()))
            if len(common_syms) < 10:
                continue
            vals = np.array([raw_by_factor[f][s] for s in common_syms])
            rets = np.array([fwd_rets[s] for s in common_syms])
            if vals.std() < 1e-12:
                continue
            ranks = rankdata(vals) / len(vals)
            ic, _ = spearmanr(ranks, rets)
            if np.isfinite(ic):
                ic_by_factor[f].append(float(ic))

    # Print summary
    logger.info("=" * 80)
    logger.info(f"{'Factor':<20} {'MeanIC':>10} {'StdIC':>8} {'ICIR':>8} {'PosRate':>10} {'N':>5} {'Verdict':>10}")
    logger.info("-" * 80)
    for f in factor_names:
        ics = ic_by_factor[f]
        if not ics:
            logger.info(f"{f:<20}  no observations")
            continue
        mean_ic = float(np.mean(ics))
        std_ic = float(np.std(ics))
        pos_rate = float(np.mean([1 if ic > 0 else 0 for ic in ics]))
        icir = mean_ic / std_ic if std_ic > 0 else 0.0
        if abs(mean_ic) >= 0.03 and pos_rate >= 0.55:
            verdict = "KEEP"
        elif abs(mean_ic) >= 0.03 and pos_rate <= 0.45:
            verdict = "INVERT"  # strong negative predictor
        elif abs(mean_ic) >= 0.02:
            verdict = "MARGINAL"
        else:
            verdict = "DROP"
        logger.info(
            f"{f:<20} {mean_ic:>+10.4f} {std_ic:>8.4f} {icir:>+8.3f} "
            f"{pos_rate:>9.1%} {len(ics):>5} {verdict:>10}"
        )


if __name__ == "__main__":
    main()
