"""Market scanner — rank a watchlist by factor score, flag overlaps with
the user's existing portfolio, return the top BUY candidates.

Complements scripts/daily_portfolio_signal.py:
  - daily_portfolio_signal answers "what do I do with what I hold?"
  - market_scanner answers "what should I consider buying?"

The scanner:
  1. Loads a watchlist from data/watchlist.json (universe + exposure_groups).
  2. Computes the same FactorScore for every symbol in the universe.
  3. Filters candidates by a regime gate — don't suggest buys in CRISIS.
  4. For each candidate, checks exposure_groups to flag overlap with
     any currently-held symbol. A candidate that overlaps on a high-weight
     group gets its score penalised (the user already has that exposure).
  5. Sorts by final score descending, returns top-N.

Design:
  - Overlap penalty is additive, not veto — an overweight-preferred
    candidate still appears, just labelled "已持有相似敞口 X" so the
    user can decide for themselves.
  - Scanner never recommends anything below the ADD threshold even if
    it's the least bad option. If nothing qualifies, return [].
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from scripts.daily_portfolio_signal import (  # noqa: E402
    DEFAULT_ADD_SCORE_THRESHOLD,
    FactorScore,
    MarketRegime,
    compute_factor_score,
)

logger = logging.getLogger(__name__)


# Pull the composite score below this threshold out of the candidate pool.
MIN_CANDIDATE_SCORE = DEFAULT_ADD_SCORE_THRESHOLD

# Penalty applied when a candidate overlaps with an already-held symbol
# in one of the exposure groups. Keeps the candidate visible but ranked
# lower so a fresh exposure dominates.
OVERLAP_PENALTY = 15.0


@dataclass(frozen=True)
class BuyCandidate:
    """One scanner output row."""

    symbol: str
    current_price: float
    score: float              # final composite after overlap penalty
    raw_score: float          # before penalty
    factor: FactorScore
    overlap_with: list[str]   # already-held symbols we overlap with
    overlap_groups: list[str]
    rationale: str            # plain-language one-liner


def load_watchlist(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    """Return (symbols, exposure_groups). Raises on malformed JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    symbols = [str(s).upper() for s in raw.get("symbols", [])]
    groups_raw = raw.get("exposure_groups", {})
    groups: dict[str, list[str]] = {
        str(k): [str(s).upper() for s in v] for k, v in groups_raw.items()
    }
    return symbols, groups


def find_overlaps(
    candidate: str,
    held_symbols: set[str],
    exposure_groups: dict[str, list[str]],
) -> tuple[list[str], list[str]]:
    """Return (overlapping_held_symbols, matching_groups).

    A candidate overlaps with a held symbol if they both appear in the
    same exposure group. Groups can enumerate specific tickers or act
    as broad categories (MEGA_TECH_SINGLE includes all FAANG).
    """
    overlaps: set[str] = set()
    groups_hit: list[str] = []
    for group_name, members in exposure_groups.items():
        if candidate not in members:
            continue
        held_in_group = {s for s in members if s in held_symbols and s != candidate}
        if held_in_group:
            overlaps.update(held_in_group)
            groups_hit.append(group_name)
    return sorted(overlaps), groups_hit


def scan_watchlist(
    closes: dict[str, pd.Series],
    regime: MarketRegime,
    held_symbols: set[str],
    watchlist_symbols: list[str],
    exposure_groups: dict[str, list[str]],
    *,
    as_of: Optional[pd.Timestamp] = None,
    min_score: float = MIN_CANDIDATE_SCORE,
    top_n: int = 5,
    overlap_penalty: float = OVERLAP_PENALTY,
    include_held: bool = False,
) -> list[BuyCandidate]:
    """Rank the watchlist and return the top BUY candidates.

    - In CRISIS regime returns [] (don't recommend buying during a crisis).
    - `include_held = False` filters out symbols the user already holds;
      set True to rank them too (dashboard "add more of" case).
    """
    if regime.regime == "CRISIS":
        logger.info("CRISIS regime — skipping BUY candidate scan")
        return []

    candidates: list[BuyCandidate] = []
    for sym in watchlist_symbols:
        if not include_held and sym in held_symbols:
            continue
        series = closes.get(sym)
        if series is None or series.empty:
            continue
        factor = compute_factor_score(series, as_of=as_of)
        if factor is None or factor.composite < min_score:
            continue

        overlap_syms, overlap_grps = find_overlaps(sym, held_symbols, exposure_groups)
        penalty = overlap_penalty if overlap_syms else 0.0
        final_score = round(factor.composite - penalty, 2)

        current_price = float(series.dropna().iloc[-1])

        rationale = (
            f"动量 {factor.momentum_3m:.0f} · 趋势 {factor.trend_200d:.0f} · "
            f"回调 {factor.pullback:.0f} · RSI {factor.rsi_14:.0f}"
            + (
                f"  ⚠️ 已持有相似敞口 {', '.join(overlap_syms)}"
                if overlap_syms else ""
            )
        )

        candidates.append(BuyCandidate(
            symbol=sym,
            current_price=round(current_price, 4),
            score=final_score,
            raw_score=factor.composite,
            factor=factor,
            overlap_with=overlap_syms,
            overlap_groups=overlap_grps,
            rationale=rationale,
        ))

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:top_n]


def candidate_to_dict(c: BuyCandidate) -> dict:
    return {
        "symbol": c.symbol,
        "current_price": c.current_price,
        "score": c.score,
        "raw_score": c.raw_score,
        "overlap_with": c.overlap_with,
        "overlap_groups": c.overlap_groups,
        "rationale": c.rationale,
        "factor_composite": c.factor.composite,
        "factor_momentum_3m": c.factor.momentum_3m,
        "factor_trend_200d": c.factor.trend_200d,
        "factor_pullback": c.factor.pullback,
        "factor_rsi_14": c.factor.rsi_14,
    }
