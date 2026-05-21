"""Quick IC test: does FUND_NET_MARGIN cross-sectional rank predict 60d forward return?

If Mean IC >= 0.03 and IC>0 rate >= 55%, the factor is worth integrating into
CrossSectionalScorer. Otherwise skip fundamentals for the heuristic path.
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
from src.data.alpha_features import build_fund_daily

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


def main() -> None:
    symbols = _select_mixed(FALLBACK_UNIVERSE, n=50)
    logger.info(f"Downloading fundamentals for {len(symbols)} symbols...")

    fund_panel: dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols):
        df = build_fund_daily(sym, years=6)
        if df is not None and not df.empty:
            fund_panel[sym] = df
        if (i + 1) % 10 == 0:
            logger.info(f"  {i+1}/{len(symbols)} ...")
    logger.info(f"Got fundamentals for {len(fund_panel)} / {len(symbols)} symbols")

    # Download OHLCV for the same symbols (for forward returns)
    import yfinance as yf
    end = datetime.today()
    start = end - timedelta(days=int(5.5 * 365))
    ohlcv = yf.download(
        list(fund_panel.keys()),
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True, progress=False, threads=False,
    )
    if isinstance(ohlcv.columns, pd.MultiIndex):
        # select Close
        closes = ohlcv["Close"].dropna(how="all")
    else:
        closes = ohlcv[["Close"]].rename(columns={"Close": list(fund_panel.keys())[0]})

    # Align to common calendar
    common = closes.index
    logger.info(f"Price panel: {closes.shape[1]} syms × {len(common)} bars")

    # Rebalance every 60 days, compute cross-sectional rank of FUND_NET_MARGIN,
    # compare to 60-day forward return spearman.
    hold = 60
    step = 60
    factors_to_test = [
        "FUND_NET_MARGIN", "FUND_ROE", "FUND_REV_GROWTH", "FUND_FCF_MARGIN",
        "FUND_GROSS_MARGIN",
    ]

    for factor in factors_to_test:
        ic_per_date: list[float] = []
        for i in range(252, len(common) - hold, step):
            cur_date = common[i]
            fwd_date_idx = i + hold

            raw_vals: dict[str, float] = {}
            fwd_rets: dict[str, float] = {}
            for sym, fund_df in fund_panel.items():
                if sym not in closes.columns:
                    continue
                # Fundamentals as-of cur_date
                fund_idx = fund_df.index.asof(cur_date)
                if fund_idx is pd.NaT:
                    continue
                val = fund_df.loc[fund_idx, factor]
                if not np.isfinite(val):
                    continue
                # Forward return
                c_now = closes.loc[cur_date, sym]
                c_fwd = closes.iloc[fwd_date_idx][sym]
                if not np.isfinite(c_now) or not np.isfinite(c_fwd) or c_now <= 0:
                    continue
                raw_vals[sym] = float(val)
                fwd_rets[sym] = float((c_fwd - c_now) / c_now)

            if len(raw_vals) < 10:
                continue
            # Rank cross-sectionally
            syms = sorted(raw_vals.keys())
            vals = np.array([raw_vals[s] for s in syms])
            rets = np.array([fwd_rets[s] for s in syms])
            if vals.std() < 1e-12:
                continue
            ranks = rankdata(vals) / len(vals)
            ic, _ = spearmanr(ranks, rets)
            if np.isfinite(ic):
                ic_per_date.append(float(ic))

        if not ic_per_date:
            logger.info(f"{factor}: no observations")
            continue

        mean_ic = float(np.mean(ic_per_date))
        std_ic = float(np.std(ic_per_date))
        pos_rate = float(np.mean([1 if ic > 0 else 0 for ic in ic_per_date]))
        icir = mean_ic / std_ic if std_ic > 0 else 0.0
        verdict = "KEEP" if (abs(mean_ic) >= 0.03 and pos_rate >= 0.55) else "MARGINAL" if abs(mean_ic) >= 0.02 else "DROP"
        logger.info(
            f"{factor:<22}  MeanIC={mean_ic:+.4f}  StdIC={std_ic:.4f}  "
            f"ICIR={icir:+.3f}  PosRate={pos_rate:.1%}  n={len(ic_per_date)}  → {verdict}"
        )


if __name__ == "__main__":
    main()
