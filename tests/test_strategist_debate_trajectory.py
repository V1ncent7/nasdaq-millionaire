"""Round 4: strategist must read the debate confidence-shift signal.

Round 3 added `bull_confidence_shift` / `bear_confidence_shift` to
DebateResult, but the strategist still only consumed the static last-round
reasoning. That made the new signal a dead letter.

This round threads the trajectory into:

  1. The strategist context block — shifts are surfaced numerically with
     a derived convergence label (`bear_dominated`, `bull_dominated`,
     `entrenched`, `balanced`).
  2. The synthesis system prompt — Step 2.5 spells out a trajectory-aware
     downgrade rule that overrides the raw verdict when the trajectory
     contradicts it (e.g., judge says "balanced" but bear shifted +0.20
     while bull shifted -0.18 → strategist must lean bearish).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.strategist import (
    ChiefStrategist,
    classify_debate_convergence,
)
from src.data.models import (
    AgentAnalysis,
    DebateArgument,
    DebateResult,
    FundamentalData,
    PriceData,
    RiskAssessment,
    SentimentData,
    Signal,
    StockAnalysisBundle,
    TechnicalIndicators,
)


# ─────────────────────────────────────────────────────────────────
# Convergence classifier
# ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.parametrize(
    "bull_shift,bear_shift,expected",
    [
        # Bear shifted up, bull shifted down → bear dominated
        (-0.20, +0.23, "bear_dominated"),
        # Bull shifted up, bear shifted down → bull dominated
        (+0.18, -0.21, "bull_dominated"),
        # Both nearly flat → balanced (legitimate)
        (+0.02, -0.03, "balanced"),
        # Both flat exactly → balanced
        (0.0, 0.0, "balanced"),
        # Both shifted DOWN by similar magnitude → entrenched, both
        # weakened, neither side prevailed
        (-0.12, -0.10, "entrenched"),
        # Slight one-side dominance just below 0.20 threshold → balanced
        (-0.08, +0.07, "balanced"),
        # One side strongly conceded but verdict says they 'won' is the
        # responsibility of Step 2.5 to flag — classifier just reports facts
        (-0.25, 0.0, "bear_dominated"),
    ],
)
def test_classify_debate_convergence(bull_shift, bear_shift, expected):
    assert classify_debate_convergence(bull_shift, bear_shift) == expected


# ─────────────────────────────────────────────────────────────────
# Strategist context surfaces shifts + convergence label
# ─────────────────────────────────────────────────────────────────


def _mk_bundle() -> StockAnalysisBundle:
    return StockAnalysisBundle(
        symbol="NVDA",
        company_name="NVIDIA Corp",
        price=PriceData(
            symbol="NVDA",
            current_price=800.0,
            previous_close=790.0,
            change_pct=1.27,
            high_52w=900.0,
            low_52w=400.0,
            volume=50_000_000,
            avg_volume=45_000_000,
            history_csv="",
        ),
        fundamentals=FundamentalData(symbol="NVDA"),
        technicals=TechnicalIndicators(symbol="NVDA", current_price=800.0),
        sentiment=SentimentData(),
    )


def _mk_analysis(signal: Signal, conf: float) -> AgentAnalysis:
    return AgentAnalysis(
        signal=signal,
        confidence=conf,
        reasoning="x",
        key_factors=["a"],
    )


def _mk_arg(side: str, conf: float, points: list[str]) -> DebateArgument:
    return DebateArgument(
        position=side,
        arguments=points,
        evidence=points,
        confidence=conf,
        reasoning=f"{side} reasoning",
    )


def _mk_debate(bull_shift: float, bear_shift: float, verdict: str) -> DebateResult:
    bull_first = 0.70
    bull_last = bull_first + bull_shift
    bear_first = 0.65
    bear_last = bear_first + bear_shift
    return DebateResult(
        bull_case=_mk_arg("bull", bull_last, ["growth"]),
        bear_case=_mk_arg("bear", bear_last, ["valuation"]),
        verdict=verdict,
        verdict_reasoning="judge says " + verdict,
        verdict_confidence=0.6,
        key_contention_points=["valuation", "rates"],
        bull_confidence_shift=bull_shift,
        bear_confidence_shift=bear_shift,
    )


def _mk_risk() -> RiskAssessment:
    return RiskAssessment(
        risk_level="MEDIUM",
        max_position_pct=5.0,
        stop_loss_pct=8.0,
        risk_reward_ratio=2.0,
        key_risks=["x"],
        reasoning="ok",
    )


@pytest.mark.unit
def test_strategist_context_includes_confidence_shifts_when_debate_present():
    strategist = ChiefStrategist(llm=None)
    bundle = _mk_bundle()
    debate = _mk_debate(bull_shift=-0.20, bear_shift=+0.23, verdict="balanced")

    ctx = strategist._build_context(
        bundle=bundle,
        technical=_mk_analysis(Signal.BUY, 0.6),
        fundamental=_mk_analysis(Signal.HOLD, 0.5),
        sentiment=_mk_analysis(Signal.BUY, 0.55),
        risk=_mk_risk(),
        debate=debate,
        sector=None,
        memory_context="",
        philosophy=None,
    )

    # The shift values must be surfaced numerically — not just buried in
    # bull_case/bear_case reasoning.
    assert "Bull Confidence Shift" in ctx
    assert "Bear Confidence Shift" in ctx
    # Signed values (the exact format may use .2f/.0%; just check sign+digits)
    assert "-0.20" in ctx or "-20" in ctx
    assert "+0.23" in ctx or "+23" in ctx


@pytest.mark.unit
def test_strategist_context_includes_convergence_label():
    strategist = ChiefStrategist(llm=None)
    bundle = _mk_bundle()
    debate = _mk_debate(bull_shift=-0.20, bear_shift=+0.23, verdict="balanced")

    ctx = strategist._build_context(
        bundle=bundle,
        technical=_mk_analysis(Signal.BUY, 0.6),
        fundamental=_mk_analysis(Signal.HOLD, 0.5),
        sentiment=_mk_analysis(Signal.BUY, 0.55),
        risk=_mk_risk(),
        debate=debate,
        sector=None,
        memory_context="",
        philosophy=None,
    )

    assert "Convergence Signal" in ctx
    # The case above is bear-dominated — that label MUST appear so the
    # strategist cannot miss the trajectory contradicting the "balanced"
    # judge verdict.
    assert "bear_dominated" in ctx


@pytest.mark.unit
def test_strategist_context_back_compat_when_no_debate():
    """A null debate must not crash and must not emit shift block."""
    strategist = ChiefStrategist(llm=None)
    bundle = _mk_bundle()

    ctx = strategist._build_context(
        bundle=bundle,
        technical=_mk_analysis(Signal.BUY, 0.6),
        fundamental=_mk_analysis(Signal.HOLD, 0.5),
        sentiment=_mk_analysis(Signal.BUY, 0.55),
        risk=_mk_risk(),
        debate=None,
        sector=None,
        memory_context="",
        philosophy=None,
    )

    assert "Confidence Shift" not in ctx
    assert "Convergence Signal" not in ctx
    # core content still present
    assert "NVDA" in ctx


@pytest.mark.unit
def test_strategist_context_when_shifts_zero_labels_balanced():
    """A debate with default zero shifts (e.g., schema upgraded but
    upstream LLM not yet emitting) must label as 'balanced', not crash."""
    strategist = ChiefStrategist(llm=None)
    bundle = _mk_bundle()
    debate = _mk_debate(bull_shift=0.0, bear_shift=0.0, verdict="balanced")

    ctx = strategist._build_context(
        bundle=bundle,
        technical=_mk_analysis(Signal.BUY, 0.6),
        fundamental=_mk_analysis(Signal.HOLD, 0.5),
        sentiment=_mk_analysis(Signal.BUY, 0.55),
        risk=_mk_risk(),
        debate=debate,
        sector=None,
        memory_context="",
        philosophy=None,
    )

    assert "Convergence Signal" in ctx
    assert "balanced" in ctx


# ─────────────────────────────────────────────────────────────────
# Synthesis prompt rule
# ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_strategist_system_prompt_declares_trajectory_rule():
    """The strategist's system.md must spell out a trajectory-aware
    downgrade rule that triggers when verdict contradicts the shifts."""
    p = (
        Path(__file__).resolve().parent.parent
        / "roles" / "chief_strategist" / "prompts" / "system.md"
    )
    text = p.read_text(encoding="utf-8")
    # Anchors so a future prompt rewrite that drops the rule fails CI
    for anchor in (
        "Confidence Shift",
        "Convergence Signal",
        "trajectory",
        "bear_dominated",
        "bull_dominated",
    ):
        assert anchor in text, (
            f"missing trajectory-rule anchor in strategist system.md: {anchor!r}"
        )
