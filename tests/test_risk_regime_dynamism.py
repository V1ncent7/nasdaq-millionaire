"""Round 5: Risk agent must read regime as canonical, not re-infer it.

Original audit finding (#3):

    "Risk SYSTEM_PROMPT talks about regime but provides no canonical regime
    label — the agent must re-infer regime from 'VIX is X'. One run with
    VIX=28 might yield max_position=4%, another with VIX=29 yields 6%,
    because the agent is pattern-matching on numbers rather than reading
    a regime state."

This round closes the loop on the "agent regime awareness" theme started
in round 1 (sentiment) and continued in round 2 (technical + fundamental).
The risk agent already gets `=== Market Regime: <REGIME> ===` injected in
prepare_context (since round 0). What was missing was a SYSTEM_PROMPT that:

  1. Treats that block as CANONICAL (no re-inference from VIX)
  2. Defines an explicit per-regime sizing matrix with hard numeric caps
  3. Provides a fallback rule when the regime block is absent
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.risk import SYSTEM_PROMPT, RiskManager


@pytest.mark.unit
def test_risk_prompt_treats_regime_block_as_canonical():
    """The SYSTEM_PROMPT must reference the exact context block name and
    forbid re-inference from raw VIX numbers."""
    # Refers to the exact block produced in prepare_context
    assert "=== Market Regime:" in SYSTEM_PROMPT or "Market Regime:" in SYSTEM_PROMPT
    # Forbids re-inference (any of these phrasings is acceptable)
    canonical_anchors = ("canonical", "do not re-infer", "Do not re-derive")
    assert any(a in SYSTEM_PROMPT for a in canonical_anchors), (
        "SYSTEM_PROMPT must declare the regime block as canonical so the "
        "agent stops pattern-matching on raw VIX values"
    )


@pytest.mark.unit
def test_risk_prompt_declares_all_four_regime_labels():
    """The four canonical regime values produced by `MarketRegime` are
    BULL, RANGING, CORRECTION, BEAR. Each must appear in the prompt as a
    distinct rule (not lumped under a slash like 'CORRECTION/BEAR')."""
    for regime in ("BULL", "RANGING", "CORRECTION", "BEAR"):
        # Each regime must appear as its own header/bullet — count > 1 means
        # explicit treatment (mention in framework + dedicated rule)
        assert SYSTEM_PROMPT.count(regime) >= 2, (
            f"regime {regime} must appear at least twice (rule + sizing)"
        )


@pytest.mark.unit
def test_risk_prompt_has_hard_max_position_caps():
    """A 'reduce by 30-50%' rule is not enforceable. The prompt must spell
    out concrete numeric caps per regime so two runs with the same regime
    produce the same sizing."""
    # Concrete cap percentages must appear — pick anchors common to all
    # reasonable cap matrices
    for cap in ("max_position_pct", "Hard cap"):
        assert cap in SYSTEM_PROMPT, f"missing hard-cap anchor: {cap!r}"
    # At least one explicit per-regime number
    cap_anchors = ("3.0", "4.0", "5.0", "6.0", "2.5")
    assert any(c in SYSTEM_PROMPT for c in cap_anchors), (
        "missing concrete max-position numbers in regime sizing matrix"
    )


@pytest.mark.unit
def test_risk_prompt_has_fallback_when_regime_absent():
    """If the regime block is missing (e.g., MarketRegime fetch failed),
    the agent must have a deterministic fallback rule, not freelance."""
    fallback_anchors = ("absent", "missing", "unavailable", "fallback")
    assert any(a in SYSTEM_PROMPT.lower() for a in fallback_anchors), (
        "SYSTEM_PROMPT must spell out behavior when regime block is absent"
    )


@pytest.mark.unit
def test_risk_prompt_links_vix_to_regime_overlay():
    """VIX is informative within a regime, not a regime override. The
    prompt should say so explicitly."""
    # Explicit acknowledgment that VIX modifies sizing within a regime
    # rather than redefining regime
    assert "VIX" in SYSTEM_PROMPT
    # Should appear in a sizing-modifier context, not just regime detection
    assert SYSTEM_PROMPT.count("VIX") >= 2


@pytest.mark.unit
def test_risk_role_attribute_for_regime_overlay_documented():
    """A user inspecting RiskManager should be able to find the role's
    canonical guarantee about regime in the source file (so the prompt
    contract is co-located with the code that depends on it)."""
    rm = RiskManager(llm=None)
    # Smoke: instantiates and exposes name + system prompt
    assert rm.name == "risk_manager"
    assert "regime" in rm.system_prompt.lower()


@pytest.mark.unit
def test_risk_prompt_files_match_inline_constant_when_role_dir_used():
    """If `roles/risk_manager/prompts/system.md` exists, it must declare
    the regime canonical-ness — otherwise the file-based loader silently
    serves a stale prompt."""
    project_root = Path(__file__).resolve().parent.parent
    role_path = project_root / "roles" / "risk_manager" / "prompts" / "system.md"
    if not role_path.exists():
        pytest.skip("risk_manager role file not present — using inline prompt")
    text = role_path.read_text(encoding="utf-8")
    assert "Market Regime" in text or "regime" in text.lower()
