"""Unit tests for the quant-vs-LLM conflict detector."""
from __future__ import annotations

import pytest

from src.data.models import FinalRecommendation, RiskAssessment, Signal
from scripts.quant_llm_conflict import detect


def _make_rec(signal: Signal, action_advice: str | None = None) -> FinalRecommendation:
    risk = RiskAssessment(
        risk_level="LOW", max_position_pct=5.0, stop_loss_pct=8.0,
        risk_reward_ratio=2.5, key_risks=["test"], reasoning="test",
    )
    return FinalRecommendation(
        symbol="NVDA", company_name="Nvidia", current_price=220.0,
        signal=signal, confidence=0.7,
        technical_summary="x", fundamental_summary="x", sentiment_summary="x",
        risk_assessment=risk, catalysts=["test"],
        action_advice=action_advice,
    )


class TestStopLossRules:
    def test_stop_loss_llm_agrees(self):
        rec = _make_rec(Signal.SELL, "EXIT")
        c = detect("STOP_LOSS", rec)
        assert c.final_action == "STOP_LOSS"
        assert c.scale_factor == 1.0
        assert c.conflict_level == "none"
        assert c.winner == "agreement"

    def test_stop_loss_llm_bullish_quant_still_wins(self):
        # Mechanical tripwire: quant wins regardless.
        rec = _make_rec(Signal.STRONG_BUY, "ADD")
        c = detect("STOP_LOSS", rec)
        assert c.final_action == "STOP_LOSS"
        assert c.scale_factor == 1.0
        assert c.conflict_level == "major"
        assert c.winner == "quant"


class TestTakeProfitRules:
    def test_take_profit_llm_agrees(self):
        rec = _make_rec(Signal.SELL, "TRIM")
        c = detect("TAKE_PROFIT", rec)
        assert c.final_action == "TAKE_PROFIT"
        assert c.scale_factor == 1.0
        assert c.conflict_level == "none"

    def test_take_profit_llm_bullish_half_size(self):
        # Compromise: partial trim instead of full TP.
        rec = _make_rec(Signal.BUY, "HOLD")
        c = detect("TAKE_PROFIT", rec)
        assert c.final_action == "TAKE_PROFIT"
        assert c.scale_factor == 0.5
        assert c.conflict_level == "minor"
        assert c.winner == "quant"


class TestAddRules:
    def test_add_both_bullish(self):
        rec = _make_rec(Signal.BUY, "ADD")
        c = detect("ADD", rec)
        assert c.final_action == "ADD"
        assert c.scale_factor == 1.0
        assert c.winner == "agreement"

    def test_add_llm_bearish_cancels_add(self):
        rec = _make_rec(Signal.SELL, "TRIM")
        c = detect("ADD", rec)
        assert c.final_action == "HOLD"
        assert c.scale_factor == 0.0
        assert c.conflict_level == "major"
        assert c.winner == "llm"

    def test_add_llm_neutral_cancels_add(self):
        """Retail-UX rule (feat/retail-ux-redesign): LLM HOLD cancels an ADD.

        Old behaviour was scale=0.5 half-size hedge. New behaviour: when LLM
        has no clear bullish signal, we do NOT buy — "when in doubt, don't buy"
        beats half-sized entries that confuse beginners.
        """
        rec = _make_rec(Signal.HOLD, "HOLD")
        c = detect("ADD", rec)
        assert c.final_action == "HOLD"
        assert c.scale_factor == 0.0
        assert c.conflict_level == "minor"
        assert c.winner == "llm"
        assert "放弃本次加仓" in c.reason or "no" in c.reason.lower()


class TestHoldRules:
    def test_hold_llm_agrees(self):
        rec = _make_rec(Signal.HOLD, "HOLD")
        c = detect("HOLD", rec)
        assert c.final_action == "HOLD"
        assert c.winner == "agreement"
        assert c.conflict_level == "none"

    def test_hold_llm_strong_buy_advisory_only(self):
        rec = _make_rec(Signal.STRONG_BUY, "ADD")
        c = detect("HOLD", rec)
        assert c.final_action == "HOLD"
        assert c.conflict_level == "minor"

    def test_hold_llm_strong_sell_flagged(self):
        rec = _make_rec(Signal.STRONG_SELL, "EXIT")
        c = detect("HOLD", rec)
        assert c.final_action == "HOLD"
        assert c.conflict_level == "minor"
        assert "复核" in c.reason


class TestMissingLLM:
    def test_no_llm_falls_back_to_quant(self):
        c = detect("ADD", None)
        assert c.final_action == "ADD"
        assert c.winner == "quant"
        assert "LLM 分析缺失" in c.reason
