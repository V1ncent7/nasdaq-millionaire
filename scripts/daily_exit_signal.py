"""Daily exit-signal monitor — Breadth-Collapse detector.

Deployable companion to the 21-year backtest. Reads the current live
portfolio state from a JSON file, fetches the most recent OHLCV bar per
symbol, and prints a one-word verdict every trading day:

    GO        — keep holding; nothing triggered today.
    FLATTEN   — breadth-collapse trigger fired; exit all positions
                today or on the next open.

The rule is the one that survived our 21y head-to-head (see Appendix C
of docs/WHITEPAPER_SPY_OVERLAY.md, Daniel-Moskowitz 2016 momentum-crash
literature):

    For each open position, compute
        dd = close_today / max(close since entry) - 1
    Count positions where dd ≤ -breadth_dd_threshold. If the share of
    such positions ≥ breadth_fraction_threshold, emit FLATTEN.

Defaults: dd=−10 %, fraction=60 %. These are the parameters backtested at
Sharpe 1.68 / MaxDD −19.0 % (vs baseline 1.70 / −20.5 %) over 2005-2026.

Position state (JSON schema, `--positions` path):
    [
      {"symbol": "AAPL", "entry_date": "2026-03-15"},
      {"symbol": "NVDA", "entry_date": "2026-04-02"},
      ...
    ]

Invocation:
    .venv/bin/python scripts/daily_exit_signal.py \\
        --positions data/current_positions.json

Exit code is 0 on GO, 1 on FLATTEN — so you can chain this into cron
/ CI and let the exit code drive downstream automation.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("daily_exit_signal")


@dataclass(frozen=True)
class PositionState:
    """Minimal per-position state the monitor needs.

    `entry_date` is the trading day the position was opened. We pull
    closes from that date forward and compute the running peak to get
    the breadth-DD input.

    `avg_cost` is the average purchase price. Optional — required only
    for cost-basis (actual-loss) breadth checks. When omitted, cost-DD
    metrics are left at 0 and the verdict falls back to peak-DD logic.
    """

    symbol: str
    entry_date: pd.Timestamp
    avg_cost: Optional[float] = None


@dataclass(frozen=True)
class BreadthVerdict:
    """Result of a single daily breadth check.

    Two independent breadth metrics are computed:

    - **Peak-DD** ("drawdown_share") — share of positions that have
      fallen ≥ `dd_threshold` from their post-entry peak. This is the
      momentum-exhaustion signal that 21y backtest validated.

    - **Cost-DD** ("cost_loss_share") — share of positions that are
      down ≥ `dd_threshold` vs their purchase price (avg_cost). This
      is the actual-loss signal more intuitive for buy-and-hold
      investors. Populated only when avg_cost is provided.

    Which one gates the FLATTEN decision is chosen by `trigger_on` on
    `evaluate_breadth`.
    """

    verdict: str             # "GO" or "FLATTEN"
    n_positions: int
    n_drawdown: int          # peak-DD triggers
    drawdown_share: float    # peak-DD breadth share
    details: list[tuple[str, float]]   # [(symbol, peak_dd_fraction), ...]
    # Cost-basis metrics — zero when avg_cost unavailable.
    n_cost_loss: int = 0
    cost_loss_share: float = 0.0
    cost_details: list[tuple[str, float]] = field(default_factory=list)
    trigger_on: str = "peak"


def _load_positions(path: Path) -> list[PositionState]:
    if not path.exists():
        raise FileNotFoundError(f"positions file not found: {path}")
    raw = json.loads(path.read_text())
    if not isinstance(raw, list):
        raise ValueError(f"positions JSON must be a list, got {type(raw).__name__}")
    positions: list[PositionState] = []
    for row in raw:
        if "symbol" not in row or "entry_date" not in row:
            raise ValueError(f"position row missing symbol/entry_date: {row!r}")
        avg_cost_raw = row.get("avg_cost")
        avg_cost: Optional[float] = None
        if avg_cost_raw is not None:
            try:
                avg_cost = float(avg_cost_raw)
                if avg_cost <= 0:
                    avg_cost = None
            except (TypeError, ValueError):
                avg_cost = None
        positions.append(PositionState(
            symbol=str(row["symbol"]).upper(),
            entry_date=pd.Timestamp(row["entry_date"]).tz_localize(None),
            avg_cost=avg_cost,
        ))
    return positions


def _fetch_closes(
    symbols: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, pd.Series]:
    """Batch-download daily closes for `symbols` over [start, end]."""
    if not symbols:
        return {}
    frame = yf.download(
        symbols, start=start.strftime("%Y-%m-%d"),
        end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True, progress=False, group_by="column",
    )
    if frame is None or frame.empty:
        logger.warning("yfinance returned empty frame for %d symbols", len(symbols))
        return {}
    closes: dict[str, pd.Series] = {}
    if isinstance(frame.columns, pd.MultiIndex) and "Close" in frame.columns.get_level_values(0):
        close_block = frame["Close"]
        for sym in symbols:
            if sym in close_block.columns:
                s = close_block[sym].dropna()
                if len(s):
                    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                    closes[sym] = s.astype(float)
    else:
        # Single-symbol path — frame has no outer symbol level.
        if "Close" in frame.columns and len(symbols) == 1:
            s = frame["Close"].dropna()
            if len(s):
                s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                closes[symbols[0]] = s.astype(float)
    missing = set(symbols) - set(closes)
    if missing:
        logger.warning("no close data for %d symbols: %s",
                       len(missing), ", ".join(sorted(missing))[:120])
    return closes


def evaluate_breadth(
    positions: list[PositionState],
    closes: dict[str, pd.Series],
    *,
    dd_threshold: float,
    fraction_threshold: float,
    as_of: Optional[pd.Timestamp] = None,
    trigger_on: str = "peak",
) -> BreadthVerdict:
    """Pure-function breadth evaluator — easy to unit test.

    Two metrics are always computed (cost-DD only when avg_cost is set):

    - `peak_dd`  = today / max(close since entry) − 1
    - `cost_dd`  = today / avg_cost − 1         (requires avg_cost)

    `trigger_on` selects which metric gates the FLATTEN verdict:

    - `"peak"`  — legacy behaviour. Fire when share of positions with
      peak_dd ≤ -dd_threshold is ≥ fraction_threshold.
    - `"cost"`  — fire when share of positions with cost_dd ≤
      -dd_threshold is ≥ fraction_threshold. Positions missing avg_cost
      do not contribute to the cost-share count. If zero positions have
      avg_cost, silently degrades to "peak".
    - `"both"`  — conservative. Fire only when BOTH peak-share AND
      cost-share meet fraction_threshold.

    `as_of` pins the evaluation day. If None, uses the latest bar. All
    closes strictly after `as_of` are ignored.
    """
    if trigger_on not in ("peak", "cost", "both"):
        raise ValueError(
            f"trigger_on must be 'peak' | 'cost' | 'both', got {trigger_on!r}"
        )
    if not positions:
        return BreadthVerdict("GO", 0, 0, 0.0, [], trigger_on=trigger_on)

    peak_details: list[tuple[str, float]] = []
    cost_details: list[tuple[str, float]] = []
    n_peak_drawdown = 0
    n_cost_loss = 0
    n_scored_peak = 0
    n_scored_cost = 0

    for p in positions:
        s = closes.get(p.symbol)
        if s is None or s.empty:
            continue
        window = s[s.index >= p.entry_date]
        if as_of is not None:
            window = window[window.index <= as_of]
        if window.empty:
            continue
        today = float(window.iloc[-1])

        peak = float(window.cummax().iloc[-1])
        if peak > 0:
            peak_dd = today / peak - 1.0
            peak_details.append((p.symbol, peak_dd))
            n_scored_peak += 1
            if peak_dd <= -dd_threshold:
                n_peak_drawdown += 1

        if p.avg_cost is not None and p.avg_cost > 0:
            cost_dd = today / p.avg_cost - 1.0
            cost_details.append((p.symbol, cost_dd))
            n_scored_cost += 1
            if cost_dd <= -dd_threshold:
                n_cost_loss += 1

    if n_scored_peak == 0:
        return BreadthVerdict("GO", 0, 0, 0.0, [], trigger_on=trigger_on)

    peak_share = n_peak_drawdown / n_scored_peak
    cost_share = n_cost_loss / n_scored_cost if n_scored_cost > 0 else 0.0

    # Resolve trigger. If cost-mode requested but no avg_cost data, degrade.
    effective_trigger = trigger_on
    if trigger_on == "cost" and n_scored_cost == 0:
        effective_trigger = "peak"

    if effective_trigger == "peak":
        fires = peak_share >= fraction_threshold
    elif effective_trigger == "cost":
        fires = cost_share >= fraction_threshold
    else:  # "both"
        fires = (peak_share >= fraction_threshold) and (
            n_scored_cost > 0 and cost_share >= fraction_threshold
        )
    verdict = "FLATTEN" if fires else "GO"

    return BreadthVerdict(
        verdict=verdict,
        n_positions=n_scored_peak,
        n_drawdown=n_peak_drawdown,
        drawdown_share=peak_share,
        details=peak_details,
        n_cost_loss=n_cost_loss,
        cost_loss_share=cost_share,
        cost_details=cost_details,
        trigger_on=effective_trigger,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--positions", type=Path, required=True,
                   help="JSON file with current open positions.")
    p.add_argument("--breadth-dd", type=float, default=0.10,
                   help="Per-position DD threshold vs peak since entry "
                        "(default 0.10 = -10%%).")
    p.add_argument("--breadth-fraction", type=float, default=0.60,
                   help="Share of positions required to trigger FLATTEN "
                        "(default 0.60 = 60%%).")
    p.add_argument("--lookback-buffer-days", type=int, default=7,
                   help="Extra days past max entry_date to request OHLCV "
                        "(covers weekends + holidays; default 7).")
    p.add_argument("--as-of", type=str, default=None,
                   help="ISO date to pin the evaluation day (default: "
                        "latest bar).")
    p.add_argument("--trigger-on", type=str, default="peak",
                   choices=["peak", "cost", "both"],
                   help="Which DD metric gates the FLATTEN verdict "
                        "(default 'peak' — backtest legacy). 'cost' uses "
                        "cost-basis DD instead (requires avg_cost in the "
                        "positions file); 'both' is the conservative "
                        "intersection.")
    p.add_argument("--verbose", action="store_true",
                   help="Print per-position DD breakdown.")
    args = p.parse_args()

    positions = _load_positions(args.positions)
    if not positions:
        logger.info("No open positions — nothing to monitor.")
        print("GO")
        return 0

    earliest = min(p.entry_date for p in positions)
    end = pd.Timestamp.today().normalize()
    if args.as_of:
        end = pd.Timestamp(args.as_of).tz_localize(None)

    logger.info("Fetching closes for %d symbols from %s to %s ...",
                len(positions), earliest.date(), end.date())
    closes = _fetch_closes(
        sorted({p.symbol for p in positions}),
        start=earliest - pd.Timedelta(days=args.lookback_buffer_days),
        end=end,
    )

    verdict = evaluate_breadth(
        positions, closes,
        dd_threshold=args.breadth_dd,
        fraction_threshold=args.breadth_fraction,
        as_of=end if args.as_of else None,
        trigger_on=args.trigger_on,
    )

    logger.info(
        "Breadth check (trigger=%s): peak %d/%d (%.0f%%), cost %d/%d (%.0f%%) → %s",
        verdict.trigger_on,
        verdict.n_drawdown, verdict.n_positions, verdict.drawdown_share * 100,
        verdict.n_cost_loss,
        len(verdict.cost_details) if verdict.cost_details else 0,
        verdict.cost_loss_share * 100,
        verdict.verdict,
    )
    if args.verbose and verdict.details:
        logger.info("Per-position peak-DD since entry:")
        for sym, dd in sorted(verdict.details, key=lambda x: x[1]):
            flag = "*" if dd <= -args.breadth_dd else " "
            logger.info("  %s  %-6s  %+6.2f%%", flag, sym, dd * 100)
        if verdict.cost_details:
            logger.info("Per-position cost-DD:")
            cost_map = dict(verdict.cost_details)
            for sym in sorted(cost_map):
                dd = cost_map[sym]
                flag = "*" if dd <= -args.breadth_dd else " "
                logger.info("  %s  %-6s  %+6.2f%%", flag, sym, dd * 100)

    # One-word verdict to stdout (easy to grep / pipe).
    print(verdict.verdict)
    return 1 if verdict.verdict == "FLATTEN" else 0


if __name__ == "__main__":
    sys.exit(main())
