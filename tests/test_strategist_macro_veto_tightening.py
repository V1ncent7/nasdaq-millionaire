"""Round 6: close the escape hatches in the strategist macro veto.

Original audit finding (#4):

    ELEVATED stress: "downgrade UNLESS 20d relative strength AND quant ≥70"
        → ANY stock beating SPY in 20 days bypasses the veto, even at
          β=2.2. In a normal up-week, ~50% of the universe beats SPY,
          so the escape becomes the rule.

    HIGH stress: STRONG_BUY allowed if quant ≥80 AND β<1.2 AND defensive
          → conjunction so restrictive it is almost never invoked, BUT
          the agent THINKS it has discretion, leaving room for hedge cases.

This round tightens both:

  1. ELEVATED escape adds `AND β ≤ 1.3` and bumps quant threshold to 75.
  2. HIGH gets an absolute ceiling: STRONG_BUY is BLOCKED outright;
     the (quant ≥80, β<1.2, defensive) escape only allows BUY at most.
  3. Plus an absolute floor: HIGH + β > 1.2 → max signal HOLD, no exceptions.
"""
from __future__ import annotations

from pathlib import Path

import pytest


_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "roles" / "chief_strategist" / "prompts" / "system.md"
)


@pytest.fixture(scope="module")
def prompt_text() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8")


# ─────────────────────────────────────────────────────────────────
# ELEVATED tightening
# ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_elevated_escape_requires_beta_cap(prompt_text):
    """The ELEVATED escape clause must include a beta upper bound so
    high-beta names can't bypass via 20d relative strength alone."""
    # The fix anchor — explicit beta ≤ 1.3 in the ELEVATED rule
    elevated_section = _extract_elevated_section(prompt_text)
    assert "1.3" in elevated_section or "≤ 1.3" in elevated_section, (
        "ELEVATED escape clause must add an explicit beta cap (β ≤ 1.3)"
    )


@pytest.mark.unit
def test_elevated_escape_quant_threshold_at_least_75(prompt_text):
    """Bump escape clause's minimum quant from 70 to 75 — empirically a
    70 floor lets in too many marginal names during ELEVATED stress."""
    elevated_section = _extract_elevated_section(prompt_text)
    # 75 must appear; if 70 still present without explicit "75" it's a fail
    assert "75" in elevated_section, (
        "ELEVATED escape must require quant ≥ 75 (was 70 — too lenient)"
    )


# ─────────────────────────────────────────────────────────────────
# HIGH ceiling
# ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_high_blocks_strong_buy_outright(prompt_text):
    """Under HIGH systemic risk, STRONG_BUY must be blocked outright —
    no escape clause may upgrade past BUY."""
    high_section = _extract_high_section(prompt_text)
    # Anchor phrasings: any of these is acceptable
    block_anchors = (
        "STRONG_BUY is blocked",
        "STRONG_BUY is BLOCKED",
        "STRONG_BUY blocked",
        "no STRONG_BUY",
        "max signal at most BUY",
        "max signal is BUY",
    )
    assert any(a in high_section for a in block_anchors), (
        "HIGH section must declare STRONG_BUY blocked outright. "
        f"None of these found: {block_anchors}"
    )


@pytest.mark.unit
def test_high_high_beta_floor_is_hold(prompt_text):
    """Under HIGH + β > 1.2, the absolute floor is HOLD with no override."""
    high_section = _extract_high_section(prompt_text)
    # The combined HIGH+high-beta absolute ceiling must be present.
    # Acceptable phrasings (any one):
    has_absolute = any(
        anchor in high_section
        for anchor in (
            "absolute ceiling",
            "regardless of any other criterion",
            "regardless of any other condition",
            "no exception",
            "no exceptions",
        )
    )
    assert has_absolute, (
        "HIGH section must declare the β>1.2 → HOLD ceiling as ABSOLUTE "
        "(no escape clause), not subject to override."
    )
    # And the HOLD ceiling must be in the same section
    assert "HOLD" in high_section


@pytest.mark.unit
def test_high_escape_only_permits_up_to_buy(prompt_text):
    """The (quant ≥80, β<1.2, defensive) escape under HIGH must EXPLICITLY
    cap at BUY — no STRONG_BUY upgrades — to remove the agent's perceived
    discretion."""
    high_section = _extract_high_section(prompt_text)
    # The escape line should explicitly say BUY (not STRONG_BUY) and
    # mention the constraint
    cap_anchors = (
        "at most BUY",
        "max BUY",
        "ceiling at BUY",
        "permits BUY",
        "allows BUY (not STRONG_BUY)",
    )
    assert any(a in high_section for a in cap_anchors), (
        "HIGH escape clause must explicitly cap at BUY"
    )


# ─────────────────────────────────────────────────────────────────
# Veto citation discipline
# ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_veto_must_cite_numeric_briefing_evidence(prompt_text):
    """Existing rule already requires citing VIX + curve numbers in the
    veto string. Make sure round 6 didn't accidentally drop it."""
    high_section = _extract_high_section(prompt_text)
    # The example veto sentence with numeric anchors must remain
    assert "VIX" in high_section
    assert "VETO" in high_section


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────


def _extract_elevated_section(text: str) -> str:
    start = text.find("Systemic Risk: ELEVATED")
    end = text.find("Systemic Risk: HIGH")
    assert start != -1 and end != -1 and start < end, (
        "Could not locate ELEVATED/HIGH sections — test cannot scope assertions."
    )
    return text[start:end]


def _extract_high_section(text: str) -> str:
    start = text.find("Systemic Risk: HIGH")
    # End at the next horizontal rule / next ### or "If the briefing"
    end_candidates = [
        text.find("If the briefing", start),
        text.find("\n### ", start),
    ]
    end_candidates = [e for e in end_candidates if e != -1]
    end = min(end_candidates) if end_candidates else len(text)
    return text[start:end]
