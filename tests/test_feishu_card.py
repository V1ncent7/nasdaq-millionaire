"""Unit tests for scripts/feishu_card.py — 3-section card rendering."""
from __future__ import annotations

import pandas as pd
import pytest

from scripts.daily_portfolio_signal import (
    DailySignal, MarketRegime, PositionAction, FactorScore,
)
from scripts.market_scanner import BuyCandidate
from scripts.quant_llm_conflict import detect
from scripts.feishu_card import (
    build_card,
    build_section_1_summary,
    build_section_2_positions,
    build_section_3_candidates,
)
from src.data.models import FinalRecommendation, RiskAssessment, Signal


def _mk_regime(name="NORMAL", mult=1.0):
    return MarketRegime(
        spy_price=580, spy_52w_high=610, spy_dd=-0.05, regime=name,
        size_multiplier=mult, advice=f"{name} advice",
    )


def _mk_action(symbol, action, cost_dd=None, shares=10, tier="core", note="test"):
    factor = FactorScore(momentum_3m=70, trend_200d=65, pullback=80, rsi_14=55, composite=70)
    return PositionAction(
        symbol=symbol, current_price=100.0, shares=shares, avg_cost=90.0,
        market_value=shares * 100, cost_dd=cost_dd, peak_dd=-0.02,
        factor_score=factor, action=action, reason=f"{action} reason", note=note, tier=tier,
    )


def _mk_signal(regime=None, actions=None):
    regime = regime or _mk_regime()
    actions = actions or []
    counts = {"STOP_LOSS": 0, "TAKE_PROFIT": 0, "ADD": 0, "HOLD": 0}
    for a in actions:
        counts[a.action] = counts.get(a.action, 0) + 1
    return DailySignal(
        as_of=pd.Timestamp("2026-04-19"), regime=regime, actions=actions,
        n_positions=len(actions),
        n_stop_loss=counts["STOP_LOSS"], n_take_profit=counts["TAKE_PROFIT"],
        n_add=counts["ADD"], n_hold=counts["HOLD"],
        total_market_value=sum(a.market_value for a in actions),
        total_cost_basis=sum((a.avg_cost or 0) * a.shares for a in actions),
    )


def _mk_rec(symbol, signal=Signal.BUY, action_advice="ADD", pt_low=None, pt_high=None):
    risk = RiskAssessment(risk_level="MEDIUM", max_position_pct=5.0, stop_loss_pct=8.0,
                          risk_reward_ratio=2.5, key_risks=["test"], reasoning="test")
    return FinalRecommendation(
        symbol=symbol, company_name=symbol, current_price=100, signal=signal,
        confidence=0.7, technical_summary="技术面 " + symbol,
        fundamental_summary="基本面 " + symbol, sentiment_summary="情绪 " + symbol,
        risk_assessment=risk, catalysts=["test"], beginner_advice="建议",
        price_target_low=pt_low, price_target_high=pt_high,
        action_advice=action_advice,
    )


class TestSection1Summary:
    """Developer-mode tests — retail-mode equivalents live in test_retail_ux.py."""

    def test_includes_regime_and_counts(self):
        signal = _mk_signal(_mk_regime("CAUTION", 0.85), [
            _mk_action("NVDA", "TAKE_PROFIT", cost_dd=0.25),
        ])
        out = build_section_1_summary(signal, {}, display_mode="developer")
        assert "CAUTION" in out
        assert "× 0.85" in out
        assert "🟠 止盈 1" in out
        assert "CAUTION advice" in out

    def test_flags_major_and_minor_conflicts(self):
        signal = _mk_signal(actions=[_mk_action("NVDA", "ADD")])
        rec = _mk_rec("NVDA", signal=Signal.STRONG_SELL, action_advice="EXIT")
        conflicts = {"NVDA": detect("ADD", rec)}
        out = build_section_1_summary(signal, conflicts, display_mode="developer")
        # ADD + STRONG_SELL → major conflict, cancels ADD
        assert "🚨" in out
        assert "NVDA" in out


class TestSection2Positions:
    def test_actionable_first_then_hold(self):
        signal = _mk_signal(actions=[
            _mk_action("NVDA", "ADD", cost_dd=0.05),
            _mk_action("XLE", "HOLD", cost_dd=0.03),
        ])
        conflicts = {
            "NVDA": detect("ADD", _mk_rec("NVDA", Signal.BUY, "ADD")),
            "XLE": detect("HOLD", _mk_rec("XLE", Signal.HOLD, "HOLD")),
        }
        out = build_section_2_positions(signal, {
            "NVDA": _mk_rec("NVDA", Signal.BUY, "ADD"),
            "XLE": _mk_rec("XLE", Signal.HOLD, "HOLD"),
        }, conflicts, display_mode="developer")
        # Actionable NVDA appears before held XLE
        assert out.index("NVDA") < out.index("XLE")
        assert "需要变动的持仓" in out
        assert "保持持有" in out

    def test_no_llm_data_still_renders(self):
        signal = _mk_signal(actions=[_mk_action("NVDA", "ADD", cost_dd=0.05)])
        conflicts = {"NVDA": detect("ADD", None)}
        out = build_section_2_positions(signal, {}, conflicts, display_mode="developer")
        assert "NVDA" in out
        # Should NOT blow up on missing LLM data
        assert "LLM 建议" not in out

    def test_take_profit_partial_scale_shown(self):
        signal = _mk_signal(actions=[_mk_action("NVDA", "TAKE_PROFIT", cost_dd=0.30)])
        llm = _mk_rec("NVDA", Signal.BUY, "HOLD")
        conflicts = {"NVDA": detect("TAKE_PROFIT", llm)}
        out = build_section_2_positions(
            signal, {"NVDA": llm}, conflicts, display_mode="developer",
        )
        assert "50%" in out  # scale factor shown when < 1.0 (developer mode)


class TestSection3Candidates:
    def test_empty_candidate_list_still_renders(self):
        out = build_section_3_candidates([], {}, display_mode="developer")
        assert "无满足因子门槛" in out

    def test_top_n_limit_respected(self):
        factor = FactorScore(momentum_3m=70, trend_200d=65, pullback=80, rsi_14=55, composite=70)
        cands = [
            BuyCandidate(symbol=f"SYM{i}", current_price=100 + i, score=80 - i,
                         raw_score=80 - i, factor=factor, overlap_with=[],
                         overlap_groups=[], rationale="test")
            for i in range(5)
        ]
        out = build_section_3_candidates(cands, {}, top_n=3, display_mode="developer")
        assert "SYM0" in out
        assert "SYM2" in out
        assert "SYM3" not in out  # cut off at top_n=3

    def test_section3_retail_renders_dedicated_stop_loss_line(self):
        """If beginner_advice contains '跌破 $XXX 就卖', the card must
        surface it on its own dedicated line so the operator sees the
        stop without scanning the long advice paragraph."""
        factor = FactorScore(
            momentum_3m=98, trend_200d=95, pullback=92, rsi_14=60, composite=96,
        )
        cand = BuyCandidate(
            symbol="USO", current_price=129.97, score=96.0, raw_score=96.0,
            factor=factor, overlap_with=[], overlap_groups=[], rationale="test",
        )
        advice = (
            "等到 $128 再买 50 股 (约 $6,400,占总资金 5%)。"
            "跌破 $125 就卖,涨到 $140 先卖 1/3。该价格条件仅今日有效。"
        )
        rec = _mk_rec("USO", action_advice="WAIT")
        # Inject our fivestar-clean advice into the rec
        rec = rec.model_copy(update={"beginner_advice": advice, "current_price": 129.97})
        out = build_section_3_candidates([cand], {"USO": rec}, top_n=1, display_mode="retail")
        # The stop-loss phrase must appear at least once (rendered in the
        # advice line) AND as its own 🛑 line.
        assert out.count("跌破 $125 就卖") >= 2, (
            "stop-loss phrase should be on the advice line AND on a dedicated 🛑 line"
        )
        assert "🛑" in out

    def test_section3_retail_preserves_long_fivestar_advice(self):
        """Long advice (<=280 chars) must render in full, no truncation,
        so the triad (entry + stop + target + validity) stays visible."""
        factor = FactorScore(
            momentum_3m=98, trend_200d=95, pullback=92, rsi_14=60, composite=96,
        )
        cand = BuyCandidate(
            symbol="USO", current_price=129.97, score=96.0, raw_score=96.0,
            factor=factor, overlap_with=[], overlap_groups=[], rationale="test",
        )
        advice = (
            "等到 $128 再买 50 股 (约 $6,400,占总资金 5%)。"
            "跌破 $125 就卖,涨到 $140 先卖 1/3。该价格条件仅今日有效。"
        )
        assert len(advice) < 280
        rec = _mk_rec("USO", action_advice="WAIT").model_copy(
            update={"beginner_advice": advice, "current_price": 129.97},
        )
        out = build_section_3_candidates(
            [cand], {"USO": rec}, top_n=1, display_mode="retail",
        )
        # Every key clause must survive rendering.
        for phrase in (
            "等到 $128 再买",
            "跌破 $125 就卖",
            "涨到 $140",
            "仅今日有效",
        ):
            assert phrase in out, f"missing phrase from rendered card: {phrase}"


class TestCardAssembly:
    def test_build_card_produces_feishu_shape(self):
        signal = _mk_signal(actions=[_mk_action("NVDA", "ADD", cost_dd=0.05)])
        conflicts = {"NVDA": detect("ADD", None)}
        card = build_card(signal, {}, [], {}, conflicts, display_mode="developer")
        assert card["header"]["title"]["tag"] == "plain_text"
        assert "每日组合信号" in card["header"]["title"]["content"]
        assert card["header"]["template"] in {"green", "yellow", "orange", "red", "blue"}
        # 5 elements: section1, hr, section2, hr, section3
        assert len(card["elements"]) == 5
        hrs = [e for e in card["elements"] if e["tag"] == "hr"]
        assert len(hrs) == 2

    def test_build_card_retail_default(self):
        signal = _mk_signal(actions=[_mk_action("NVDA", "ADD", cost_dd=0.05)])
        conflicts = {"NVDA": detect("ADD", None)}
        card = build_card(signal, {}, [], {}, conflicts)  # default=retail
        # Retail header: neutral "今日股票提示" — no "机制" / regime label
        assert "今日股票提示" in card["header"]["title"]["content"]
        assert "每日组合信号" not in card["header"]["title"]["content"]
        assert len(card["elements"]) == 5
