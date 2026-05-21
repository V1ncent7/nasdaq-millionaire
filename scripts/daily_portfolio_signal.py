"""Daily portfolio signal — per-position 4-way actions + SPY market regime.

Supersedes the breadth-collapse rule (Appendix D) for retail / buy-and-hold
users. Two independent layers:

  1. **Per-position action** — 4-way classification for each holding:
        STOP_LOSS    cost_dd  ≤ -stop_threshold
                     (hard exit; realised loss bigger than thesis permits)
        TAKE_PROFIT  cost_dd  ≥ +take_profit_threshold  AND momentum rolling over
                     (large unrealised gain + trend weakening)
        ADD          regime ≠ CRISIS AND factor_score ≥ add_threshold
                     AND cost_dd < +take_profit_threshold
                     (uptrend continues, not overextended, market healthy)
        HOLD         default

  2. **Market regime** (SPY drawdown from 52-week high) — NORMAL /
     CAUTION / DEFENSIVE / CRISIS with a position-size multiplier for
     **new** additions. Existing positions are not forcibly scaled.

A single bad position doesn't dump the whole portfolio; a market-wide
pullback scales sizing without dumping individual winners.

Pure functions — take data in, return dataclasses. No I/O here; the
cron wrapper pulls yfinance and persists JSONL.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


# ── Tunable thresholds ───────────────────────────────────────────────────────

# Per-position action thresholds
DEFAULT_STOP_THRESHOLD = 0.15          # cost_dd ≤ -15% → STOP_LOSS
DEFAULT_TAKE_PROFIT_THRESHOLD = 0.30   # cost_dd ≥ +30% → TAKE_PROFIT candidate
DEFAULT_ADD_SCORE_THRESHOLD = 70.0     # factor_score ≥ 70 → ADD candidate

# ── ADD gates (P0 + P1) ──────────────────────────────────────────────────────
# Gates that suppress an ADD signal even when the factor composite is high.
# Motivation: the pure-momentum score is blind to (a) concentration risk in
# positions already at/near their cap, (b) exhaustion signals at the top, and
# (c) breakouts without volume confirmation. Without these gates the system
# chases late-stage trends and over-concentrates winners.
#
# G1 — Concentration cap:
#   Block ADD when current_position_value / portfolio_total_mv exceeds
#   (MAX_SINGLE_POSITION_PCT × ADD_GATE_CONCENTRATION_RATIO). With 10% cap and
#   0.75 ratio: any position already at >= 7.5% of portfolio skips ADD.
MAX_SINGLE_POSITION_PCT = 0.10          # default concentration ceiling per name
ADD_GATE_CONCENTRATION_RATIO = 0.75     # % of cap at which ADD is suppressed
#
# G2 — Overbought gate: RSI(14) > 70 is the textbook overbought line; adding
#   at RSI 75+ historically produces worse forward returns than waiting for
#   the mean-reversion pullback.
ADD_GATE_RSI_OVERBOUGHT = 70.0
#
# G3 — Volume confirmation: require recent volume to be at least X% of the
#   20-day average. Breakouts on thin volume (<0.8×) routinely fail.
ADD_GATE_VOLUME_RATIO_MIN = 0.80

# Market regime bands — SPY drawdown from rolling 252-day high.
REGIME_CAUTION_DD = 0.05
REGIME_DEFENSIVE_DD = 0.10
REGIME_CRISIS_DD = 0.20

REGIME_MULT_NORMAL = 1.00
REGIME_MULT_CAUTION = 0.85
REGIME_MULT_DEFENSIVE = 0.67
REGIME_MULT_CRISIS = 0.33

SPY_LOOKBACK_DAYS = 252


# ── Data types ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PositionInfo:
    """Rich per-position state for the signal layer."""

    symbol: str
    entry_date: pd.Timestamp
    avg_cost: Optional[float] = None
    shares: float = 0.0
    note: str = ""
    # Tier governs which actions the signal + LLM layers will recommend:
    #   core  = fully managed (can trigger STOP_LOSS / TAKE_PROFIT / ADD / HOLD)
    #   watch = trigger-only (STOP_LOSS / TAKE_PROFIT / HOLD — no ADD)
    # Defaults to "core" for backward compatibility with existing position files.
    tier: str = "core"


@dataclass(frozen=True)
class FactorScore:
    """Transparent, single-ticker factor evaluation.

    All four factors are rank-style signals so they can be averaged
    into a 0-100 composite without unit conversion.
    """

    momentum_3m: float      # percentile 0-100 of 3-month return
    trend_200d: float       # percentile 0-100 of (price / SMA200 - 1)
    pullback: float         # 0-100: 100 = healthy mild pullback, 0 = crashing
    rsi_14: float           # 0-100: rsi value, inverted-weighted in composite
    composite: float        # 0-100 composite score


@dataclass(frozen=True)
class PositionAction:
    """Signal output for one position. `action` is one of
    HOLD / STOP_LOSS / TAKE_PROFIT / ADD."""

    symbol: str
    current_price: float
    shares: float
    avg_cost: Optional[float]
    market_value: float
    cost_dd: Optional[float]   # gain/loss vs avg_cost
    peak_dd: float             # drawdown from post-entry peak
    factor_score: Optional[FactorScore]
    action: str
    reason: str
    note: str = ""
    tier: str = "core"


@dataclass(frozen=True)
class MarketRegime:
    """SPY-derived regime classifier."""

    spy_price: float
    spy_52w_high: float
    spy_dd: float
    regime: str
    size_multiplier: float
    advice: str


@dataclass(frozen=True)
class DailySignal:
    """Full output of one daily evaluation."""

    as_of: pd.Timestamp
    regime: MarketRegime
    actions: list[PositionAction]
    n_positions: int
    n_stop_loss: int
    n_take_profit: int
    n_add: int
    n_hold: int
    total_market_value: float
    total_cost_basis: float


# ── Factor scoring ───────────────────────────────────────────────────────────


def _logistic_map(value: float, scale: float) -> float:
    """Map a (typically fractional) value to 0-100 via a logistic.
    0 → 50; +scale → ~73; +2·scale → ~88; -scale → ~27. Predictable and
    independent of the ticker's self-history, which matters for short
    series and newly-IPO'd names.
    """
    import math
    if scale <= 0:
        return 50.0
    try:
        z = value / scale
        return round(100.0 / (1.0 + math.exp(-z)), 2)
    except OverflowError:
        return 100.0 if value > 0 else 0.0


def compute_factor_score(
    closes: pd.Series,
    *,
    as_of: Optional[pd.Timestamp] = None,
) -> Optional[FactorScore]:
    """Compute a transparent 4-factor composite from close prices alone.

    Requires at least 210 bars (~10 months). Returns None if not enough
    data is available — the caller should downgrade ADD/TAKE_PROFIT
    logic to "need more data."

    Each sub-factor is mapped to 0-100 via a logistic so the composite
    is directly interpretable without worrying about reference-window
    distribution shifts.
    """
    if closes is None or closes.empty:
        return None
    s = closes.dropna().astype(float)
    if as_of is not None:
        s = s[s.index <= as_of]
    if len(s) < 210:
        return None

    price = float(s.iloc[-1])

    # --- 1) 3-month momentum: return over the last ~63 bars ---
    mom_3m_val = price / float(s.iloc[-63]) - 1.0 if len(s) >= 64 else 0.0
    # Map to 0-100: +10% 3m → ~73, +20% → ~88, -10% → ~27, -20% → ~12
    mom_3m_rank = _logistic_map(mom_3m_val, scale=0.10)

    # --- 2) Trend: price vs 200-day SMA ---
    sma200 = float(s.tail(200).mean())
    trend_val = price / sma200 - 1.0 if sma200 > 0 else 0.0
    # Map: +5% above SMA200 → ~73, +10% → ~88, below SMA → < 50
    trend_rank = _logistic_map(trend_val, scale=0.08)

    # --- 3) Pullback: we want healthy mild pullbacks, not crashes.
    # Compute distance from 20-day high. Score = 100 - abs(dist)%, clipped 0-100.
    high_20 = float(s.tail(20).max())
    dist = 0.0 if high_20 <= 0 else (price - high_20) / high_20  # ≤ 0
    # dist ~ 0: at the high → score 90 (overextended, less attractive to ADD)
    # dist ~ -0.03: mild pullback → score 100 (sweet spot for ADD)
    # dist ~ -0.10: larger pullback → score 50
    # dist ≤ -0.20: crashing → score 0
    pullback_score = max(0.0, min(100.0,
        100.0 - abs(dist) * 500.0 + (0.0 if dist >= -0.02 else 20.0)
    ))

    # --- 4) RSI-14 — classic mean-reversion gauge ---
    diffs = s.diff().dropna().tail(14).values
    gains = np.where(diffs > 0, diffs, 0.0)
    losses = np.where(diffs < 0, -diffs, 0.0)
    avg_gain = float(np.mean(gains)) if len(gains) > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
    if avg_loss == 0:
        rsi = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi = 100.0 - 100.0 / (1.0 + rs)

    # Composite weighting:
    # - Momentum + trend get 35% each (the alpha drivers)
    # - Pullback: 20% (entry-timing polish)
    # - RSI: 10% (small — 50-70 sweet spot; clip extremes)
    rsi_term = 100.0 - abs(rsi - 60.0) * 2.5  # peak at RSI 60
    rsi_term = max(0.0, min(100.0, rsi_term))

    composite = round(
        mom_3m_rank * 0.35
        + trend_rank * 0.35
        + pullback_score * 0.20
        + rsi_term * 0.10,
        2,
    )

    return FactorScore(
        momentum_3m=mom_3m_rank,
        trend_200d=trend_rank,
        pullback=round(pullback_score, 2),
        rsi_14=round(rsi, 2),
        composite=composite,
    )


# ── Market regime ────────────────────────────────────────────────────────────


def evaluate_market_regime(
    spy_closes: pd.Series,
    *,
    as_of: Optional[pd.Timestamp] = None,
    caution_dd: float = REGIME_CAUTION_DD,
    defensive_dd: float = REGIME_DEFENSIVE_DD,
    crisis_dd: float = REGIME_CRISIS_DD,
    lookback_days: int = SPY_LOOKBACK_DAYS,
) -> MarketRegime:
    if spy_closes.empty:
        raise ValueError("spy_closes must be non-empty")
    series = spy_closes.dropna().astype(float)
    if as_of is not None:
        series = series[series.index <= as_of]
    if series.empty:
        raise ValueError("SPY series empty after as_of filtering")

    spy_price = float(series.iloc[-1])
    window = series.tail(lookback_days) if len(series) > lookback_days else series
    spy_high = float(window.max())
    if spy_high <= 0:
        raise ValueError(f"Non-positive SPY high {spy_high}")
    spy_dd = spy_price / spy_high - 1.0
    abs_dd = -spy_dd if spy_dd < 0 else 0.0

    if abs_dd >= crisis_dd:
        regime, mult = "CRISIS", REGIME_MULT_CRISIS
        advice = (
            f"SPY 自 52 周高点回撤 {abs_dd * 100:.1f}% — 进入危机档，"
            "大幅缩减新增仓位，增加现金 / 短债缓冲。"
        )
    elif abs_dd >= defensive_dd:
        regime, mult = "DEFENSIVE", REGIME_MULT_DEFENSIVE
        advice = (
            f"SPY 回撤 {abs_dd * 100:.1f}% — 进入防御档，"
            "新增仓位缩到 2/3，不建议开新仓。"
        )
    elif abs_dd >= caution_dd:
        regime, mult = "CAUTION", REGIME_MULT_CAUTION
        advice = (
            f"SPY 回撤 {abs_dd * 100:.1f}% — 轻度警示，"
            "新增仓位略降到 85%。"
        )
    else:
        regime, mult = "NORMAL", REGIME_MULT_NORMAL
        advice = (
            f"SPY 距 52 周高点 {abs_dd * 100:.1f}%，市场运行正常 — "
            "按计划建仓 / 再平衡。"
        )

    return MarketRegime(
        spy_price=round(spy_price, 2),
        spy_52w_high=round(spy_high, 2),
        spy_dd=round(spy_dd, 6),
        regime=regime,
        size_multiplier=round(mult, 4),
        advice=advice,
    )


# ── Per-position action ──────────────────────────────────────────────────────


def _check_add_gates(
    *,
    current_market_value: float,
    portfolio_total_mv: Optional[float],
    factor: FactorScore,
    volumes: Optional[pd.Series],
    max_single_position_pct: float,
) -> Optional[str]:
    """Return a reason string if any ADD gate fails (→ suppress ADD → HOLD).

    Return None when every gate passes (ADD is allowed).

    The three gates here encode hygiene that the pure-momentum factor score
    ignores: concentration risk, overbought tops, and volumeless breakouts.
    All three hit hard in the 2026-04-20 run where 5/5 ADD signals were
    flagged by the LLM as "don't add here."
    """
    # G1 — concentration cap. Only meaningful when we know the total book.
    if portfolio_total_mv and portfolio_total_mv > 0:
        current_pct = current_market_value / portfolio_total_mv
        cap = max_single_position_pct * ADD_GATE_CONCENTRATION_RATIO
        if current_pct >= cap:
            return (
                f"仓位集中度 {current_pct * 100:.1f}% ≥ 门禁 "
                f"{cap * 100:.1f}%(单品上限 {max_single_position_pct * 100:.0f}% × "
                f"{ADD_GATE_CONCENTRATION_RATIO:.0%})— 即便趋势强,加仓会过度集中"
            )

    # G2 — overbought gate (RSI > 70). Waiting a few days for mean reversion
    # beats chasing into an extended move.
    if factor.rsi_14 > ADD_GATE_RSI_OVERBOUGHT:
        return (
            f"RSI {factor.rsi_14:.0f} > {ADD_GATE_RSI_OVERBOUGHT:.0f} "
            "(超买) — 等回调到 RSI 60 附近再加"
        )

    # G3 — volume confirmation. Compute 5-bar recent volume vs 20-bar average.
    if volumes is not None and not volumes.empty:
        v = volumes.dropna().astype(float)
        if len(v) >= 20:
            recent5 = float(v.tail(5).mean())
            avg20 = float(v.tail(20).mean())
            if avg20 > 0:
                ratio = recent5 / avg20
                if ratio < ADD_GATE_VOLUME_RATIO_MIN:
                    return (
                        f"近 5 日成交量 / 20 日均值 = {ratio:.2f}× "
                        f"< {ADD_GATE_VOLUME_RATIO_MIN:.2f}× — 缺乏量能确认"
                    )

    return None  # all gates passed


def evaluate_position(
    position: PositionInfo,
    closes: pd.Series,
    regime: MarketRegime,
    *,
    as_of: Optional[pd.Timestamp] = None,
    stop_threshold: float = DEFAULT_STOP_THRESHOLD,
    take_profit_threshold: float = DEFAULT_TAKE_PROFIT_THRESHOLD,
    add_score_threshold: float = DEFAULT_ADD_SCORE_THRESHOLD,
    volumes: Optional[pd.Series] = None,
    portfolio_total_mv: Optional[float] = None,
    max_single_position_pct: float = MAX_SINGLE_POSITION_PCT,
) -> Optional[PositionAction]:
    """4-way action. Priority: STOP_LOSS > TAKE_PROFIT > ADD > HOLD.

    New in P0/P1: ADD is gated by `_check_add_gates` (concentration, RSI,
    volume). Gates are bypassed for STOP_LOSS / TAKE_PROFIT (mechanical rules).
    """
    if closes is None or closes.empty:
        return None
    series = closes.dropna().astype(float)
    window = series[series.index >= position.entry_date]
    if as_of is not None:
        window = window[window.index <= as_of]
    if window.empty:
        return None

    current_price = float(window.iloc[-1])
    peak = float(window.cummax().iloc[-1])
    peak_dd = (current_price / peak - 1.0) if peak > 0 else 0.0

    cost_dd: Optional[float] = None
    if position.avg_cost is not None and position.avg_cost > 0:
        cost_dd = current_price / position.avg_cost - 1.0

    # Factor score needs full history, not just post-entry
    factor = compute_factor_score(series, as_of=as_of)

    driving_dd = cost_dd if cost_dd is not None else peak_dd
    action = "HOLD"
    reason = ""
    market_value = current_price * position.shares

    if driving_dd <= -stop_threshold:
        action = "STOP_LOSS"
        basis = "相对成本" if cost_dd is not None else "自入场峰值"
        reason = (
            f"{basis}回撤 {driving_dd * 100:+.2f}%，已跌破止损线 "
            f"−{stop_threshold * 100:.0f}% — 建议清仓。"
        )
    elif cost_dd is not None and cost_dd >= take_profit_threshold:
        # Take-profit candidate — need a rollover signal to fire
        momentum_weak = (
            factor is not None
            and (factor.momentum_3m < 50 or factor.rsi_14 > 75)
        )
        if momentum_weak:
            action = "TAKE_PROFIT"
            reason = (
                f"盈利 {cost_dd * 100:+.2f}% ≥ {take_profit_threshold * 100:.0f}%，"
                f"且动量信号转弱（RSI {factor.rsi_14:.0f} / "
                f"3月动量百分位 {factor.momentum_3m:.0f}）— 建议分批止盈。"
            )
        else:
            action = "HOLD"
            reason = (
                f"盈利 {cost_dd * 100:+.2f}%，已到止盈区但动量仍强 — "
                "继续持有，等动量拐头再分批止盈。"
            )
    elif (
        position.tier == "core"
        and regime.regime != "CRISIS"
        and factor is not None
        and factor.composite >= add_score_threshold
        and (cost_dd is None or cost_dd < take_profit_threshold)
    ):
        # ADD only fires for core-tier positions. Watch-tier positions are trigger-only.
        # P0 + P1: apply concentration / overbought / volume gates before confirming ADD.
        gate_reason = _check_add_gates(
            current_market_value=market_value,
            portfolio_total_mv=portfolio_total_mv,
            factor=factor,
            volumes=volumes,
            max_single_position_pct=max_single_position_pct,
        )
        if gate_reason is not None:
            # Gate failed: demote to HOLD and explain the suppressed signal.
            action = "HOLD"
            reason = (
                f"因子综合评分 {factor.composite:.0f} 达标但 ADD 门禁触发: "
                f"{gate_reason}。建议等待更好入场点。"
            )
        else:
            action = "ADD"
            reason = (
                f"因子综合评分 {factor.composite:.0f} ≥ {add_score_threshold:.0f}，"
                f"动量 {factor.momentum_3m:.0f} / 趋势 {factor.trend_200d:.0f}，"
                f"大盘 {regime.regime}，门禁全部通过 — 建议加仓"
                f"（额度 × {regime.size_multiplier:.2f}）。"
            )
    else:
        action = "HOLD"
        if cost_dd is not None:
            reason = f"相对成本 {cost_dd * 100:+.2f}%，无触发信号，继续持有。"
        else:
            reason = f"自入场峰值 {peak_dd * 100:+.2f}%（无成本价），继续持有。"

    return PositionAction(
        symbol=position.symbol,
        current_price=round(current_price, 4),
        shares=position.shares,
        avg_cost=position.avg_cost,
        market_value=round(market_value, 2),
        cost_dd=(round(cost_dd, 6) if cost_dd is not None else None),
        peak_dd=round(peak_dd, 6),
        factor_score=factor,
        action=action,
        reason=reason,
        note=position.note,
        tier=position.tier,
    )


def evaluate_portfolio(
    positions: list[PositionInfo],
    closes: dict[str, pd.Series],
    spy_closes: pd.Series,
    *,
    as_of: Optional[pd.Timestamp] = None,
    stop_threshold: float = DEFAULT_STOP_THRESHOLD,
    take_profit_threshold: float = DEFAULT_TAKE_PROFIT_THRESHOLD,
    add_score_threshold: float = DEFAULT_ADD_SCORE_THRESHOLD,
    volumes: Optional[dict[str, pd.Series]] = None,
    max_single_position_pct: float = MAX_SINGLE_POSITION_PCT,
) -> DailySignal:
    """End-to-end: regime + per-position 4-way action → DailySignal.

    Two-pass: first pass computes market values + total MV (for the
    concentration gate's denominator); second pass evaluates actions with
    that total available. Running both in one pass would force the first
    ticker's ADD gate to see a zero denominator.
    """
    regime = evaluate_market_regime(spy_closes, as_of=as_of)
    volumes = volumes or {}

    # Pass 1: compute total portfolio market value so each ADD gate sees the
    # correct concentration denominator.
    total_mv = 0.0
    total_cost = 0.0
    current_prices: dict[str, float] = {}
    for p in positions:
        s = closes.get(p.symbol)
        if s is None or s.empty:
            continue
        series = s.dropna().astype(float)
        window = series[series.index >= p.entry_date]
        if as_of is not None:
            window = window[window.index <= as_of]
        if window.empty:
            continue
        price = float(window.iloc[-1])
        current_prices[p.symbol] = price
        total_mv += price * p.shares
        if p.avg_cost is not None:
            total_cost += p.avg_cost * p.shares

    # Pass 2: evaluate each position with total_mv in hand.
    actions: list[PositionAction] = []
    for p in positions:
        s = closes.get(p.symbol)
        if s is None or s.empty:
            continue
        act = evaluate_position(
            p, s, regime, as_of=as_of,
            stop_threshold=stop_threshold,
            take_profit_threshold=take_profit_threshold,
            add_score_threshold=add_score_threshold,
            volumes=volumes.get(p.symbol),
            portfolio_total_mv=total_mv,
            max_single_position_pct=max_single_position_pct,
        )
        if act is None:
            continue
        actions.append(act)

    n_stop_loss = sum(1 for a in actions if a.action == "STOP_LOSS")
    n_take_profit = sum(1 for a in actions if a.action == "TAKE_PROFIT")
    n_add = sum(1 for a in actions if a.action == "ADD")
    n_hold = sum(1 for a in actions if a.action == "HOLD")
    as_of_ts = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()

    return DailySignal(
        as_of=as_of_ts,
        regime=regime,
        actions=actions,
        n_positions=len(actions),
        n_stop_loss=n_stop_loss,
        n_take_profit=n_take_profit,
        n_add=n_add,
        n_hold=n_hold,
        total_market_value=round(total_mv, 2),
        total_cost_basis=round(total_cost, 2),
    )


# ── JSON helpers ─────────────────────────────────────────────────────────────


def signal_to_dict(sig: DailySignal) -> dict:
    return {
        "as_of": sig.as_of.strftime("%Y-%m-%d"),
        "regime": {
            "regime": sig.regime.regime,
            "spy_price": sig.regime.spy_price,
            "spy_52w_high": sig.regime.spy_52w_high,
            "spy_dd": sig.regime.spy_dd,
            "size_multiplier": sig.regime.size_multiplier,
            "advice": sig.regime.advice,
        },
        "n_positions": sig.n_positions,
        "n_stop_loss": sig.n_stop_loss,
        "n_take_profit": sig.n_take_profit,
        "n_add": sig.n_add,
        "n_hold": sig.n_hold,
        "total_market_value": sig.total_market_value,
        "total_cost_basis": sig.total_cost_basis,
        "actions": [
            {
                "symbol": a.symbol,
                "tier": a.tier,
                "action": a.action,
                "reason": a.reason,
                "current_price": a.current_price,
                "shares": a.shares,
                "avg_cost": a.avg_cost,
                "market_value": a.market_value,
                "cost_dd": a.cost_dd,
                "peak_dd": a.peak_dd,
                "note": a.note,
                "factor_composite": (
                    a.factor_score.composite if a.factor_score else None
                ),
            }
            for a in sig.actions
        ],
    }
