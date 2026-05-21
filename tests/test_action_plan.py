"""Unit tests for scripts/action_plan.py ExecutionPlan derivation."""
from __future__ import annotations

from scripts.action_plan import compute_plan, _derive_entry_zones, _round_shares
from scripts.daily_portfolio_signal import FactorScore, PositionAction
from scripts.quant_llm_conflict import ConflictAssessment, detect
from src.data.models import FinalRecommendation, RiskAssessment, Signal


def _mk_action(symbol="NVDA", action="ADD", shares=40, price=220.0, cost_dd=0.20, tier="core"):
    factor = FactorScore(momentum_3m=72, trend_200d=68, pullback=85, rsi_14=58, composite=72)
    return PositionAction(
        symbol=symbol, current_price=price, shares=shares, avg_cost=price / (1 + cost_dd) if cost_dd else None,
        market_value=shares * price, cost_dd=cost_dd, peak_dd=-0.02,
        factor_score=factor, action=action, reason="test", note="", tier=tier,
    )


def _mk_rec(signal=Signal.BUY, max_position_pct=5.0, stop_loss_pct=8.0,
            pt_low=None, pt_mid=None, pt_high=None, action_advice="ADD"):
    risk = RiskAssessment(risk_level="MEDIUM", max_position_pct=max_position_pct,
                          stop_loss_pct=stop_loss_pct, risk_reward_ratio=2.5,
                          key_risks=["test"], reasoning="test")
    return FinalRecommendation(
        symbol="NVDA", company_name="Nvidia", current_price=220, signal=signal,
        confidence=0.7, technical_summary="x", fundamental_summary="x", sentiment_summary="x",
        risk_assessment=risk, catalysts=["test"],
        price_target_low=pt_low, price_target=pt_mid, price_target_high=pt_high,
        action_advice=action_advice,
    )


def _conflict(final="ADD", scale=1.0, level="none"):
    return ConflictAssessment(
        final_action=final, scale_factor=scale, conflict_level=level,
        winner="quant", reason="test", quant_action="ADD",
        llm_signal="BUY", llm_action_advice="ADD",
    )


class TestShareRounding:
    def test_cheap_stock_rounds_to_whole_shares(self):
        # NVDA at $220 → whole shares
        assert _round_shares(6.7, 220.0) == 7.0
        assert _round_shares(3.1, 220.0) == 3.0

    def test_expensive_stock_rounds_to_half_shares(self):
        # VOO at $615 → 0.5-share increments
        assert _round_shares(6.7, 615.0) == 6.5
        assert _round_shares(3.3, 615.0) == 3.5  # 3.3*2=6.6 → round→7 → /2=3.5

    def test_small_fractions_floor_to_zero(self):
        # 0.3 shares is too small → zero (signal dies)
        assert _round_shares(0.3, 220.0) == 0.0

    def test_minimum_one_share_floor(self):
        # 0.5-0.9 should still produce at least 1 share
        assert _round_shares(0.6, 220.0) >= 1.0


class TestEntryZones:
    def test_three_zones_sum_to_one(self):
        zones = _derive_entry_zones(220.0, atr_pct=3.0, sma_50=210.0)
        assert len(zones) == 3
        total = sum(z[1] for z in zones)
        assert abs(total - 1.0) < 0.01

    def test_fallback_when_missing_atr(self):
        zones = _derive_entry_zones(220.0, atr_pct=None, sma_50=None)
        assert len(zones) == 3
        # Should still produce valid prices
        assert all(0 < z[0] < 220 or z[0] == 220 for z in zones)


class TestAddPlan:
    def test_add_produces_concrete_numbers(self):
        action = _mk_action("NVDA", "ADD", shares=40, price=220.0)
        rec = _mk_rec(pt_low=225, pt_mid=240, pt_high=265)
        plan = compute_plan(action, rec, _conflict(), portfolio_nav=100000.0, regime_size_multiplier=1.0)
        assert plan.action_type == "ADD"
        # target = 100000 × 0.05 × 1.0 × 1.0 = $5000 → 22.7 shares → rounded to 23
        assert plan.shares_delta == 23.0
        assert abs(plan.dollars_delta - 23 * 220.0) < 0.01
        assert plan.entry_zones
        assert plan.stop_loss_price < 220.0
        assert plan.price_target_low == 225
        assert plan.price_target_high == 265
        assert plan.take_profit_ladder
        assert "加仓" in plan.notes[0]

    def test_add_scaled_down_by_regime(self):
        action = _mk_action("NVDA", "ADD", shares=40, price=220.0)
        rec = _mk_rec()
        plan = compute_plan(action, rec, _conflict(), portfolio_nav=100000.0, regime_size_multiplier=0.5)
        # Half the regime mult → half the shares
        full_plan = compute_plan(action, rec, _conflict(), portfolio_nav=100000.0, regime_size_multiplier=1.0)
        assert plan.shares_delta < full_plan.shares_delta

    def test_add_scaled_down_by_conflict(self):
        action = _mk_action("NVDA", "ADD", shares=40, price=220.0)
        rec = _mk_rec()
        c = _conflict(final="ADD", scale=0.5, level="minor")
        plan = compute_plan(action, rec, c, portfolio_nav=100000.0, regime_size_multiplier=1.0)
        # Scale 50% → roughly half size
        full_plan = compute_plan(action, rec, _conflict(), portfolio_nav=100000.0, regime_size_multiplier=1.0)
        assert plan.shares_delta < full_plan.shares_delta
        assert "分歧" in "\n".join(plan.notes)


class TestStopLossAndTakeProfit:
    def test_stop_loss_plan_sells_all(self):
        action = _mk_action("NVDA", "STOP_LOSS", shares=40, price=150.0, cost_dd=-0.18)
        rec = _mk_rec(signal=Signal.SELL, action_advice="EXIT")
        c = _conflict(final="STOP_LOSS", scale=1.0)
        plan = compute_plan(action, rec, c, portfolio_nav=100000.0)
        assert plan.shares_delta == -40.0
        assert "清仓" in plan.notes[0] or "止损" in plan.notes[0]

    def test_take_profit_partial_when_llm_bullish(self):
        action = _mk_action("NVDA", "TAKE_PROFIT", shares=40, price=260.0, cost_dd=0.42)
        rec = _mk_rec(signal=Signal.BUY, action_advice="HOLD")
        # Conflict detector produces scale=0.5 for TAKE_PROFIT + LLM bullish
        c = detect("TAKE_PROFIT", rec)
        plan = compute_plan(action, rec, c, portfolio_nav=100000.0)
        assert plan.shares_delta < 0  # selling
        # Scaled 1/3 × 0.5 = 1/6 of 40 = ~6.7 → 7 shares
        assert plan.shares_delta > -15  # not a full trim


class TestHoldPlan:
    def test_hold_has_no_trade(self):
        action = _mk_action("VOO", "HOLD", shares=28, price=720.0, cost_dd=0.17)
        rec = _mk_rec()
        c = _conflict(final="HOLD", scale=1.0)
        plan = compute_plan(action, rec, c, portfolio_nav=100000.0)
        assert plan.shares_delta == 0
        assert plan.dollars_delta == 0


class TestMissingLLM:
    def test_add_without_llm_uses_defaults(self):
        action = _mk_action("NVDA", "ADD", shares=40, price=220.0)
        c = _conflict()
        # llm_rec=None → fall back to DEFAULT_POSITION_PCT (3%) and DEFAULT_STOP_PCT (8%)
        plan = compute_plan(action, None, c, portfolio_nav=100000.0, regime_size_multiplier=1.0)
        assert plan.shares_delta > 0
        assert plan.stop_loss_price is not None
        # 3% of $100K → $3000 → 13.6 shares → 14
        assert abs(plan.shares_delta - 14) <= 1
