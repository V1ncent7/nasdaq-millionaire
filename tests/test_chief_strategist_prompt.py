"""Contract tests for the chief-strategist prompt + fivestar validator.

These tests enforce the 8 hard rules introduced in Step 10 of
`roles/chief_strategist/prompts/zh_suffix.md`. They have two layers:

  1. **Prompt file contract** — the prompt actually contains each rule
     anchor. If someone deletes or weakens a rule, the test fails.
  2. **Runtime validator** — `validate_fivestar_advice` correctly flags
     compliant vs. non-compliant `beginner_advice` strings.

All tests are deterministic and LLM-free.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.framework.strategist_advice_validator import (
    BANNED_FUZZY_PHRASES,
    FivestarContext,
    extract_stop_loss_phrase,
    validate_fivestar_advice,
)

_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "roles"
    / "chief_strategist"
    / "prompts"
    / "zh_suffix.md"
)


# ──────────────────────────────────────────────────────────────────────────
# 1. Prompt file contract
# ──────────────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_prompt_file_declares_fivestar_hard_rules_section() -> None:
    text = _PROMPT_PATH.read_text(encoding="utf-8")
    # Must have a dedicated section for the fivestar rules.
    assert "Step 10" in text, "Step 10 section missing from zh_suffix.md"
    assert "五" in text and "评分" in text, (
        "fivestar anchor phrase missing; prompt must reference 五星 / 评分"
    )


@pytest.mark.unit
def test_prompt_bans_every_fuzzy_phrase() -> None:
    """Rule 1: each banned phrase must be explicitly listed in the prompt."""
    text = _PROMPT_PATH.read_text(encoding="utf-8")
    missing = [p for p in BANNED_FUZZY_PHRASES if p not in text]
    assert not missing, f"prompt missing banned-phrase anchors: {missing}"


@pytest.mark.unit
def test_prompt_requires_entry_stop_target_triad() -> None:
    """Rule 3: prompt must demand all three of entry/stop/target."""
    text = _PROMPT_PATH.read_text(encoding="utf-8")
    # Key anchors the LLM will copy from. Each must appear at least once.
    for anchor in ("跌破", "就卖", "涨到", "目标"):
        assert anchor in text, f"missing triad anchor: {anchor!r}"


@pytest.mark.unit
def test_prompt_requires_wait_trigger_plus_stop_and_validity() -> None:
    """Rules 4 + 5: WAIT trigger must pair with stop + validity window."""
    text = _PROMPT_PATH.read_text(encoding="utf-8")
    assert "等到" in text and "再买" in text, "WAIT trigger anchor missing"
    assert "仅今日有效" in text or "仅当日有效" in text, (
        "validity window anchor missing (rule 5)"
    )


# ──────────────────────────────────────────────────────────────────────────
# 2. Runtime validator
# ──────────────────────────────────────────────────────────────────────────


_CLEAN_WAIT_BUY = (
    "等到 $128 再买 50 股 (约 $6,400,占总资金 5%)。"
    "跌破 $125 就卖,涨到 $140 先卖 1/3。该价格条件仅今日有效。"
)

_CLEAN_NEW_BUY = (
    "现价 $129.97 合适,建议立即买入 40 股 (约 $5,199)。"
    "跌破 $125 就卖,涨到 $140 先卖 1/3。"
)

_NOT_RECOMMENDED = "今日不建议买入。"


@pytest.mark.unit
def test_validator_passes_clean_wait_buy_for_fivestar() -> None:
    v = validate_fivestar_advice(
        _CLEAN_WAIT_BUY,
        is_fivestar=True,
        ctx=FivestarContext(current_price=129.97),
    )
    assert v == (), f"expected clean, got violations: {v}"


@pytest.mark.unit
def test_validator_passes_clean_immediate_buy_for_fivestar() -> None:
    v = validate_fivestar_advice(
        _CLEAN_NEW_BUY,
        is_fivestar=True,
        ctx=FivestarContext(current_price=129.97),
    )
    assert v == (), f"expected clean, got violations: {v}"


@pytest.mark.unit
def test_validator_rejects_fuzzy_phrase_for_fivestar() -> None:
    bad = "等合适价格再买。"
    v = validate_fivestar_advice(
        bad,
        is_fivestar=True,
        ctx=FivestarContext(current_price=129.97),
    )
    assert any("rule1_fuzzy_phrase" in x for x in v)
    # Also missing triad, so these rules should fire:
    assert any("rule3_missing_entry" in x for x in v) or any(
        "rule3_missing_stop" in x for x in v
    )


@pytest.mark.unit
def test_validator_rejects_missing_stop_loss_for_non_wait() -> None:
    bad = "现价 $129.97 合适,建议立即买入。涨到 $140 先卖 1/3。"
    v = validate_fivestar_advice(
        bad,
        is_fivestar=True,
        ctx=FivestarContext(current_price=129.97),
    )
    assert any("rule3_missing_stop" in x for x in v)
    assert not any("rule3_missing_entry" in x for x in v)
    assert not any("rule3_missing_target" in x for x in v)


@pytest.mark.unit
def test_validator_accepts_today_not_recommended() -> None:
    v = validate_fivestar_advice(
        _NOT_RECOMMENDED,
        is_fivestar=True,
        ctx=FivestarContext(current_price=129.97, days_until_earnings=2),
    )
    # "今日不建议买入" short-circuits triad + rule-6 checks.
    assert v == (), f"expected clean, got violations: {v}"


# ──────────────────────────────────────────────────────────────────────────
# 3. Regressive / edge cases
# ──────────────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_validator_skips_non_fivestar_unconditionally() -> None:
    # Ugly advice that *would* fail the fivestar gate; for non-fivestar it
    # must pass silently — we do not want to pollute non-fivestar picks
    # with the strict hard rules.
    ugly = "等合适价格再买。"
    assert validate_fivestar_advice(ugly, is_fivestar=False) == ()


@pytest.mark.unit
def test_validator_flags_out_of_band_trigger_price() -> None:
    # Rule 7: trigger price too far from current (7% below)
    bad = (
        "等到 $120 再买 40 股。跌破 $115 就卖,涨到 $140 先卖 1/3。"
        "该价格条件仅今日有效。"
    )
    v = validate_fivestar_advice(
        bad,
        is_fivestar=True,
        ctx=FivestarContext(current_price=129.97),
    )
    assert any("rule7_price_out_of_band" in x for x in v)


@pytest.mark.unit
def test_validator_flags_vix_gate_on_buy_advice() -> None:
    # Rule 6: VIX > 25 → fivestar must be "today not recommended", not a buy
    v = validate_fivestar_advice(
        _CLEAN_NEW_BUY,
        is_fivestar=True,
        ctx=FivestarContext(current_price=129.97, vix_level=31.0),
    )
    assert any("rule6_vix_too_high" in x for x in v)


@pytest.mark.unit
def test_validator_demands_volatility_notice_on_8pct_range() -> None:
    # Rule 8: today_range_pct > 8% requires extreme-volatility notice
    v = validate_fivestar_advice(
        _CLEAN_NEW_BUY,
        is_fivestar=True,
        ctx=FivestarContext(current_price=129.97, today_range_pct=0.092),
    )
    assert any("rule8_volatility_notice_missing" in x for x in v)


@pytest.mark.unit
def test_validator_flags_trigger_without_validity() -> None:
    # Rule 5: 等到 $128 再买 ... 没有写"仅今日有效" → 违规
    bad = "等到 $128 再买 50 股。跌破 $125 就卖,涨到 $140 先卖 1/3。"
    v = validate_fivestar_advice(
        bad,
        is_fivestar=True,
        ctx=FivestarContext(current_price=129.97),
    )
    assert any("rule5_trigger_missing_validity" in x for x in v)


# ──────────────────────────────────────────────────────────────────────────
# 4. Card-side helper
# ──────────────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_extract_stop_loss_phrase_finds_snippet() -> None:
    assert (
        extract_stop_loss_phrase("等到 $128 再买。跌破 $125 就卖。")
        == "跌破 $125 就卖"
    )


@pytest.mark.unit
def test_extract_stop_loss_phrase_returns_none_when_absent() -> None:
    assert extract_stop_loss_phrase("今日不建议买入。") is None
