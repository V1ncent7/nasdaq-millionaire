"""Regression tests: Bull/Bear debate must converge, not just talk past itself.

Round 3 of the analysis-framework methodology focuses on backlog item #2
from the original audit:

    "Bull/Bear debate has no convergence mechanism — both sides emit
    one-shot opinions, the judge sees a static transcript, and after
    3 rounds both can claim 85%+ confidence in opposite conclusions."

The fix introduces:

  1. Schema  — `DebateArgument.addressed_opponent_point` and
     `addressed_action` (rebut | concede) so each R2+ contribution is
     forced to engage with the opponent's prior point.

  2. Round context — R2+ prompts list opponent's prior arguments as
     numbered citations and demand the rebuttal fields. R1 is unchanged.

  3. Verdict signal — `DebateResult.bull_confidence_shift` and
     `bear_confidence_shift` capture each side's confidence trajectory
     across rounds. Negative shift = conceded ground; small absolute
     shift on both sides = balanced; large shift on one side = the
     other side dominated. The judge reads this trajectory.

  4. Prompt rules — bull/bear system.md must declare the rebuttal
     contract so a future prompt edit that drops the rule breaks the build.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.bull_bear import DebateManager
from src.data.models import (
    AgentAnalysis,
    DebateArgument,
    DebateResult,
    FundamentalData,
    PriceData,
    SentimentData,
    Signal,
    StockAnalysisBundle,
    TechnicalIndicators,
)


# ─────────────────────────────────────────────────────────────────
# Schema contract
# ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_debate_argument_has_rebuttal_fields():
    """R2+ must carry an explicit citation of which opponent point is
    being addressed and how (rebut vs concede). R1 leaves both as None."""
    arg = DebateArgument(
        arguments=["growth catalyst"],
        evidence=["Q3 guide raised"],
        confidence=0.7,
        reasoning="bull case",
    )
    assert hasattr(arg, "addressed_opponent_point")
    assert hasattr(arg, "addressed_action")
    # default in R1 = None (no opponent yet)
    assert arg.addressed_opponent_point is None
    assert arg.addressed_action is None

    # R2+ must accept rebut|concede
    arg_r2 = DebateArgument(
        arguments=["counter-evidence"],
        evidence=["FCF expansion in Q3"],
        confidence=0.65,
        reasoning="addressing bear's debt point",
        addressed_opponent_point="bear claimed debt service is fragile",
        addressed_action="rebut",
    )
    assert arg_r2.addressed_action == "rebut"


@pytest.mark.unit
def test_debate_result_has_confidence_shift_fields():
    """The verdict must surface each side's confidence trajectory so
    downstream consumers (strategist, card) can detect domination
    (one-sided shift) vs balance (small shift on both sides)."""
    fields = DebateResult.model_fields
    assert "bull_confidence_shift" in fields
    assert "bear_confidence_shift" in fields


# ─────────────────────────────────────────────────────────────────
# Round-context contract
# ─────────────────────────────────────────────────────────────────


def _arg(side: str, conf: float, points: list[str], reasoning: str) -> DebateArgument:
    return DebateArgument(
        position=side,
        arguments=points,
        evidence=points,  # cheap fixture
        confidence=conf,
        reasoning=reasoning,
    )


@pytest.mark.unit
def test_round1_context_remains_an_opening_brief():
    mgr = DebateManager(llm=None, rounds=3)  # type: ignore[arg-type]
    ctx = mgr._round_context(1, [], [])
    assert "opening" in ctx.lower()
    # R1 must NOT demand rebuttal fields (no opponent yet)
    assert "addressed_opponent_point" not in ctx
    assert "concede" not in ctx.lower()


@pytest.mark.unit
def test_round2_context_lists_opponent_points_and_demands_rebuttal_fields():
    """Bull arguing in R2 must see bear's R1 points enumerated and be
    explicitly asked to fill the rebuttal fields."""
    mgr = DebateManager(llm=None, rounds=3)  # type: ignore[arg-type]
    bull_history = [_arg("bull", 0.80, ["growth", "moat"], "bull r1")]
    bear_history = [
        _arg(
            "bear",
            0.75,
            ["debt service fragile", "valuation rich"],
            "bear r1: rates rising kill multiples",
        )
    ]
    ctx = mgr._round_context(2, bull_history, bear_history)

    # Opponent (bear) points must appear, ideally enumerated
    assert "debt service fragile" in ctx
    assert "valuation rich" in ctx

    # The rebuttal contract MUST be spelled out
    assert "addressed_opponent_point" in ctx
    assert "addressed_action" in ctx
    # rebut / concede must both appear so the LLM picks one
    lowered = ctx.lower()
    assert "rebut" in lowered
    assert "concede" in lowered


@pytest.mark.unit
def test_round3_context_uses_most_recent_opponent_round_only():
    """Avoid blowing up tokens: R3 should reference opponent's R2 (most
    recent), not the entire transcript."""
    mgr = DebateManager(llm=None, rounds=3)  # type: ignore[arg-type]
    bull_history = [
        _arg("bull", 0.80, ["g1"], "bull r1"),
        _arg("bull", 0.72, ["g2"], "bull r2"),
    ]
    bear_history = [
        _arg("bear", 0.78, ["b1_old"], "bear r1 old point"),
        _arg("bear", 0.65, ["b2_recent"], "bear r2 most recent"),
    ]
    ctx = mgr._round_context(3, bull_history, bear_history)
    assert "b2_recent" in ctx, "R3 must cite opponent's R2 (latest) point"


# ─────────────────────────────────────────────────────────────────
# confidence_shift computation
# ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_compute_confidence_shift_helper():
    """`_compute_confidence_shift` returns last-confidence minus first."""
    mgr = DebateManager(llm=None, rounds=3)  # type: ignore[arg-type]
    history = [
        _arg("bull", 0.85, ["x"], "r1"),
        _arg("bull", 0.78, ["x"], "r2"),
        _arg("bull", 0.65, ["x"], "r3"),
    ]
    shift = mgr._compute_confidence_shift(history)
    assert shift == pytest.approx(0.65 - 0.85, abs=1e-6)
    # Edge cases
    assert mgr._compute_confidence_shift([]) == 0.0
    assert mgr._compute_confidence_shift([_arg("bull", 0.7, ["x"], "r1")]) == 0.0


# ─────────────────────────────────────────────────────────────────
# End-to-end with a mock LLM provider
# ─────────────────────────────────────────────────────────────────


class _ScriptedLLM:
    """LLMProvider stub: returns a queue of pre-built objects in order."""

    def __init__(self, queue: list):
        self._queue = list(queue)
        self.calls: list[tuple[str, str]] = []

    def analyze(self, system_prompt, user_message, response_model):
        self.calls.append((system_prompt[:60], user_message[:60]))
        if not self._queue:
            raise AssertionError("scripted LLM exhausted")
        return self._queue.pop(0)

    def chat(self, system_prompt, user_message):
        return ""

    def get_model_name(self) -> str:
        return "scripted"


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
        key_factors=["a", "b"],
    )


@pytest.mark.unit
def test_run_debate_populates_confidence_shift_on_verdict():
    """End-to-end: bull starts at 0.85, drops to 0.65 over 3 rounds.
    Bear starts at 0.55, rises to 0.78. Verdict must reflect both shifts."""
    bull_r1 = _arg("bull", 0.85, ["growth"], "bull r1")
    bear_r1 = _arg("bear", 0.55, ["valuation"], "bear r1")
    bull_r2 = DebateArgument(
        position="bull",
        arguments=["growth"],
        evidence=["x"],
        confidence=0.78,
        reasoning="bull r2 partial concede",
        addressed_opponent_point="bear: valuation rich",
        addressed_action="concede",
    )
    bear_r2 = DebateArgument(
        position="bear",
        arguments=["valuation"],
        evidence=["x"],
        confidence=0.70,
        reasoning="bear r2 strengthen",
        addressed_opponent_point="bull: growth",
        addressed_action="rebut",
    )
    bull_r3 = DebateArgument(
        position="bull",
        arguments=["growth"],
        evidence=["x"],
        confidence=0.65,
        reasoning="bull r3 further concede",
        addressed_opponent_point="bear: rate sensitivity",
        addressed_action="concede",
    )
    bear_r3 = DebateArgument(
        position="bear",
        arguments=["valuation"],
        evidence=["x"],
        confidence=0.78,
        reasoning="bear r3",
        addressed_opponent_point="bull: capex moat",
        addressed_action="rebut",
    )
    final_verdict = DebateResult(
        bull_case=bull_r3,
        bear_case=bear_r3,
        verdict="bear_wins",
        verdict_reasoning="bull conceded twice; bear strengthened evidence",
        verdict_confidence=0.7,
        key_contention_points=["valuation", "rates", "moat"],
    )

    llm = _ScriptedLLM(
        # round1 bull, round1 bear, round2 bull, round2 bear,
        # round3 bull, round3 bear, judge
        queue=[bull_r1, bear_r1, bull_r2, bear_r2, bull_r3, bear_r3, final_verdict],
    )

    mgr = DebateManager(llm=llm, rounds=3)
    bundle = _mk_bundle()
    technical = _mk_analysis(Signal.BUY, 0.6)
    fundamental = _mk_analysis(Signal.HOLD, 0.5)
    sentiment = _mk_analysis(Signal.BUY, 0.55)

    result = mgr.run_debate(bundle, technical, fundamental, sentiment)

    assert result.bull_confidence_shift == pytest.approx(0.65 - 0.85, abs=1e-6)
    assert result.bear_confidence_shift == pytest.approx(0.78 - 0.55, abs=1e-6)
    assert result.bull_case.confidence == 0.65  # last round, not stripped
    assert result.bear_case.confidence == 0.78


@pytest.mark.unit
def test_run_debate_judge_context_includes_confidence_trajectory():
    """Judge must SEE each side's per-round confidence so it can read
    the shift, not just the final stance. We assert by building the
    judge context directly from a known history."""
    mgr = DebateManager(llm=None, rounds=3)  # type: ignore[arg-type]
    bull_history = [
        _arg("bull", 0.85, ["x"], "r1"),
        _arg("bull", 0.78, ["x"], "r2"),
        _arg("bull", 0.65, ["x"], "r3"),
    ]
    bear_history = [
        _arg("bear", 0.55, ["x"], "r1"),
        _arg("bear", 0.70, ["x"], "r2"),
        _arg("bear", 0.78, ["x"], "r3"),
    ]
    ctx = mgr._build_judge_context(
        base_context="STOCK CONTEXT",
        bull_history=bull_history,
        bear_history=bear_history,
    )
    assert "Confidence Trajectory" in ctx or "trajectory" in ctx.lower()
    # Both sides' first and last % must appear
    assert "85" in ctx and "65" in ctx  # bull first/last
    assert "55" in ctx and "78" in ctx  # bear first/last


# ─────────────────────────────────────────────────────────────────
# Prompt-file contract
# ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_bull_bear_system_prompts_declare_rebuttal_contract():
    project_root = Path(__file__).resolve().parent.parent
    bull_p = project_root / "roles" / "bull_researcher" / "prompts" / "system.md"
    bear_p = project_root / "roles" / "bear_researcher" / "prompts" / "system.md"

    for p in (bull_p, bear_p):
        text = p.read_text(encoding="utf-8")
        # Anchors that must be present so a future prompt rewrite that
        # silently drops the contract breaks this test.
        assert "addressed_opponent_point" in text, f"missing rebuttal contract in {p}"
        assert "addressed_action" in text, f"missing addressed_action in {p}"
        for verb in ("rebut", "concede"):
            assert verb in text.lower(), f"missing verb {verb!r} in {p}"
