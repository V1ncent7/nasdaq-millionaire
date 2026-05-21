"""Retail-UX redesign regression suite (feat/retail-ux-redesign).

Covers three surfaces introduced in the redesign:

  1. ETF taxonomy   — `is_etf()` vs `_is_index()` membership discipline
  2. Feishu card    — divergence_note renders; tech/fund/sent narrative dropped
  3. Prompt schema  — FinalRecommendation.divergence_note field accepts/round-trips
"""
from __future__ import annotations

import pandas as pd
import pytest

from scripts.daily_portfolio_signal import (
    DailySignal, MarketRegime, PositionAction, FactorScore,
)
from scripts.feishu_card import (
    build_section_2_positions, build_section_3_candidates,
)
from scripts.market_scanner import BuyCandidate
from scripts.quant_llm_conflict import detect
from src.data.models import FinalRecommendation, RiskAssessment, Signal


# ─── helpers ────────────────────────────────────────────────────────────────

def _mk_rec(
    symbol: str,
    signal: Signal = Signal.BUY,
    action_advice: str = "ADD",
    beginner_advice: str | None = None,
    divergence_note: str | None = None,
    conflict_with_quant: bool = False,
) -> FinalRecommendation:
    risk = RiskAssessment(
        risk_level="MEDIUM", max_position_pct=5.0, stop_loss_pct=8.0,
        risk_reward_ratio=2.5, key_risks=["test"], reasoning="test",
    )
    return FinalRecommendation(
        symbol=symbol, company_name=symbol, current_price=100.0,
        signal=signal, confidence=0.7,
        technical_summary="技术面 MACD 金叉 RSI 上穿 50",  # jargon-laden — should NOT leak
        fundamental_summary="基本面 PE 25 PEG 1.2 ROE 22%",
        sentiment_summary="情绪面 fear-greed 63",
        risk_assessment=risk, catalysts=["test"],
        action_advice=action_advice, beginner_advice=beginner_advice,
        divergence_note=divergence_note,
        conflict_with_quant=conflict_with_quant,
        conflict_reason="test" if conflict_with_quant else None,
    )


def _mk_action(
    symbol: str, action: str = "ADD", cost_dd: float | None = 0.05,
) -> PositionAction:
    factor = FactorScore(momentum_3m=72, trend_200d=68, pullback=85, rsi_14=58, composite=72)
    return PositionAction(
        symbol=symbol, current_price=100.0, shares=10, avg_cost=95.0,
        market_value=1000.0, cost_dd=cost_dd, peak_dd=-0.02,
        factor_score=factor, action=action, reason=f"{action} reason",
        note="", tier="core",
    )


def _mk_signal(actions: list[PositionAction]) -> DailySignal:
    regime = MarketRegime(
        spy_price=580, spy_52w_high=610, spy_dd=-0.05,
        regime="NORMAL", size_multiplier=1.0, advice="normal advice",
    )
    counts = {"STOP_LOSS": 0, "TAKE_PROFIT": 0, "ADD": 0, "HOLD": 0}
    for a in actions:
        counts[a.action] = counts.get(a.action, 0) + 1
    return DailySignal(
        as_of=pd.Timestamp("2026-04-22"), regime=regime, actions=actions,
        n_positions=len(actions),
        n_stop_loss=counts["STOP_LOSS"], n_take_profit=counts["TAKE_PROFIT"],
        n_add=counts["ADD"], n_hold=counts["HOLD"],
        total_market_value=sum(a.market_value for a in actions),
        total_cost_basis=sum((a.avg_cost or 0) * a.shares for a in actions),
    )


# ─── 1. ETF taxonomy ────────────────────────────────────────────────────────


class TestETFTaxonomy:
    """Verify the _ETF_SYMBOLS / _PURE_INDEX_SYMBOLS / _INDEX_SYMBOLS split."""

    def test_vpl_is_etf(self):
        from src.pipeline import is_etf
        assert is_etf("VPL") is True

    def test_bare_index_is_not_etf(self):
        from src.pipeline import is_etf
        assert is_etf("^GSPC") is False
        assert is_etf("^VIX") is False

    def test_single_stock_is_not_etf(self):
        from src.pipeline import is_etf
        assert is_etf("NVDA") is False
        assert is_etf("AAPL") is False

    def test_etf_symbols_and_pure_indices_are_disjoint(self):
        from src.pipeline import _ETF_SYMBOLS, _PURE_INDEX_SYMBOLS
        assert not (_ETF_SYMBOLS & _PURE_INDEX_SYMBOLS), (
            f"overlap detected: {_ETF_SYMBOLS & _PURE_INDEX_SYMBOLS}"
        )

    def test_is_index_covers_both_etfs_and_pure_indices(self):
        from src.pipeline import _is_index
        # ETFs
        assert _is_index("VPL") and _is_index("USO") and _is_index("KWEB")
        # Pure indices
        assert _is_index("^GSPC") and _is_index("^N225")

    def test_case_insensitive(self):
        from src.pipeline import is_etf
        assert is_etf("vpl") is True
        assert is_etf("Vpl") is True


# ─── 2. Feishu card — retail-UX rendering ──────────────────────────────────


class TestFeishuRetailSurface:
    """Section-2 and Section-3 no longer leak jargon-laden summaries."""

    def test_retail_position_includes_compact_analysis_block(self):
        """Round 7: the three reasoning summaries (technical / fundamental /
        sentiment) MUST appear as a compact 3-line analysis block on the
        retail card. Without them the user sees only "what to do" and no
        "why" — feedback received on the live 2026-04-25 push.

        The summaries are truncated per dimension (~140 chars) and each
        prefixed with a dimension emoji (📈/💰/💬) so they remain readable
        on mobile but their substance is preserved.
        """
        action = _mk_action("NVDA", "ADD", cost_dd=0.05)
        rec = _mk_rec(
            "NVDA", Signal.BUY, "ADD",
            beginner_advice="买入 10 股 NVDA,跌破 $100 就卖。",
        )
        signal = _mk_signal([action])
        conflicts = {"NVDA": detect("ADD", rec)}

        out = build_section_2_positions(signal, {"NVDA": rec}, conflicts)

        # The strategist's plain-language conclusion is still front and centre
        assert "买入 10 股 NVDA" in out
        assert "策略师建议" in out

        # NEW: each reasoning dimension surfaces in the compact block
        assert "技术面" in out and "📈" in out
        assert "基本面" in out and "💰" in out
        assert "情绪面" in out and "💬" in out

        # Each per-dimension line stays compact (≤ ~160 chars before the >
        # quote prefix) so the card remains mobile-readable. We sample lines
        # that look like dimension lines.
        for line in out.splitlines():
            stripped = line.lstrip("> ").strip()
            for prefix in ("📈", "💰"):
                if stripped.startswith(prefix):
                    assert len(stripped) <= 200, (
                        f"compact reason line too long ({len(stripped)} chars): {stripped!r}"
                    )

    def test_retail_analysis_block_appears_before_strategist_advice(self):
        """Reasoning then conclusion is the natural narrative order — the
        three-dimension digest must come BEFORE `💬 策略师建议`."""
        action = _mk_action("NVDA", "ADD", cost_dd=0.05)
        rec = _mk_rec(
            "NVDA", Signal.BUY, "ADD",
            beginner_advice="买入 10 股 NVDA,跌破 $100 就卖。",
        )
        signal = _mk_signal([action])
        conflicts = {"NVDA": detect("ADD", rec)}

        out = build_section_2_positions(signal, {"NVDA": rec}, conflicts)
        first_dim_pos = min(
            [p for p in (out.find("📈"), out.find("💰"), out.find("💬 **情绪面")) if p != -1],
            default=-1,
        )
        advice_pos = out.find("策略师建议")
        assert first_dim_pos != -1, "no analysis block emitted"
        assert advice_pos != -1, "advice missing"
        assert first_dim_pos < advice_pos, (
            "analysis block must precede strategist advice "
            f"(got dim={first_dim_pos}, advice={advice_pos})"
        )

    def test_retail_analysis_block_skipped_when_summaries_empty(self):
        """If the LLM returned no reasoning summaries (degraded mode), the
        card must still render — no empty `📈 技术面:` placeholders."""
        action = _mk_action("NVDA", "ADD", cost_dd=0.05)
        rec = _mk_rec(
            "NVDA", Signal.BUY, "ADD",
            beginner_advice="买入 10 股 NVDA,跌破 $100 就卖。",
        )
        # Override the summaries to empty strings to simulate a degraded LLM run
        rec = rec.model_copy(update={
            "technical_summary": "",
            "fundamental_summary": "",
            "sentiment_summary": "",
        })
        signal = _mk_signal([action])
        conflicts = {"NVDA": detect("ADD", rec)}

        out = build_section_2_positions(signal, {"NVDA": rec}, conflicts)

        # Conclusion still shown
        assert "策略师建议" in out
        # No empty dimension lines
        assert "📈 **技术面:**" not in out
        assert "💰 **基本面:**" not in out

    def test_divergence_note_rendered_when_present(self):
        """When LLM populates divergence_note, retail card renders it verbatim
        under a "💡 温馨提示" heading (not the developer-view "机器异动预警")."""
        action = _mk_action("USO", "ADD", cost_dd=0.0)
        rec = _mk_rec(
            "USO", Signal.HOLD, "WAIT",
            beginner_advice="现在别买 USO,再等等。",
            divergence_note=(
                "我们的底层算法看到 USO 最近走势很猛,但国际原油方向不明朗,"
                "我建议先观望 — 安全第一。"
            ),
            conflict_with_quant=True,
        )
        signal = _mk_signal([action])
        conflicts = {"USO": detect("ADD", rec)}  # ADD + LLM HOLD → HOLD + divergence

        out = build_section_2_positions(signal, {"USO": rec}, conflicts)

        # Retail heading (not "机器异动预警")
        assert "温馨提示" in out
        assert "机器异动预警" not in out
        # LLM's plain-language body rendered verbatim
        assert "底层算法" in out
        assert "安全第一" in out

    def test_divergence_fallback_when_llm_forgot_note(self):
        """Major-conflict retail fallback: action-oriented copy that tells
        the user what to do, not how the internal mechanism disagreed."""
        action = _mk_action("NVDA", "ADD", cost_dd=0.0)
        rec = _mk_rec(
            "NVDA", Signal.SELL, "EXIT",
            beginner_advice="卖掉 NVDA。",
            divergence_note=None,  # LLM forgot
            conflict_with_quant=True,
        )
        signal = _mk_signal([action])
        conflicts = {"NVDA": detect("ADD", rec)}  # ADD + LLM SELL → HOLD (major)

        out = build_section_2_positions(signal, {"NVDA": rec}, conflicts)

        # Retail fallback speaks TO the user, not ABOUT the mechanism
        assert "情况比较复杂" in out or "再多看几天" in out
        # Must NOT leak internal vocabulary
        assert "底层算法和策略师判断不一致" not in out
        assert "机器异动预警" not in out

    def test_divergence_fallback_for_minor_conflict(self):
        """Minor-conflict retail fallback: softer action hint, still no
        internal-mechanism jargon."""
        action = _mk_action("USO", "ADD", cost_dd=0.0)
        rec = _mk_rec(
            "USO", Signal.HOLD, "WAIT",
            beginner_advice="现在别买 USO,等等。",
            divergence_note=None,
            conflict_with_quant=False,
        )
        signal = _mk_signal([action])
        conflicts = {"USO": detect("ADD", rec)}
        assert conflicts["USO"].conflict_level == "minor"

        out = build_section_2_positions(signal, {"USO": rec}, conflicts)

        assert "需要留意" in out or "继续观察" in out
        # No internal-mechanism jargon
        assert "轻度分歧" not in out
        assert "策略师判断为准" not in out
        assert "机器异动预警" not in out

    def test_emoji_follows_resolved_action_not_quant_action(self):
        """Header emoji must match the RESOLVED action, not the quant's
        originating action. Otherwise a vetoed ADD renders as '🔵 USO 保持'
        and confuses the retail reader."""
        action = _mk_action("USO", "ADD", cost_dd=0.0)
        rec = _mk_rec(
            "USO", Signal.HOLD, "WAIT",
            beginner_advice="现在别买 USO。",
        )
        signal = _mk_signal([action])
        conflicts = {"USO": detect("ADD", rec)}  # ADD + LLM HOLD → HOLD
        assert conflicts["USO"].final_action == "HOLD"

        out = build_section_2_positions(signal, {"USO": rec}, conflicts)
        # Retail header: green HOLD emoji + bold ticker (no backticks) + 先留意
        assert "🟢 **USO**" in out
        assert "先留意" in out
        # NOT the blue ADD emoji
        assert "🔵 **USO**" not in out


class TestRetailDisplayMode:
    """The top-level display_mode contract — retail vs developer isolation."""

    def test_retail_section1_drops_spy_stats(self):
        signal = _mk_signal([_mk_action("NVDA", "ADD")])
        from scripts.feishu_card import build_section_1_summary
        out = build_section_1_summary(signal, {}, display_mode="retail")
        # Retail must NOT leak SPY ticker detail / "仓位倍率" / 52W
        assert "SPY $" not in out
        assert "仓位倍率" not in out
        assert "52W" not in out
        # Retail MUST show plain-language regime description
        assert "平稳运行" in out or "可以按平常节奏" in out

    def test_retail_section1_retail_count_wording(self):
        signal = _mk_signal([
            _mk_action("NVDA", "ADD"),
            _mk_action("QQQ", "HOLD"),
            _mk_action("VOO", "HOLD"),
        ])
        from scripts.feishu_card import build_section_1_summary
        out = build_section_1_summary(signal, {}, display_mode="retail")
        # Retail wording — plain-language counts, no 4-emoji breakdown
        assert "需要操作" in out
        assert "继续持有" in out
        # The developer-mode raw "🔴 止损 0 · 🟠 止盈 0" row must not appear
        assert "🔴 止损" not in out
        assert "🟠 止盈" not in out

    def test_retail_held_list_drops_backticks_and_llm_label(self):
        signal = _mk_signal([
            _mk_action("NVDA", "HOLD", cost_dd=0.05),
            _mk_action("QQQ", "HOLD", cost_dd=0.03),
        ])
        llm = {
            "NVDA": _mk_rec("NVDA", Signal.HOLD, "HOLD", beginner_advice="继续持有。"),
            "QQQ": _mk_rec("QQQ", Signal.BUY, "HOLD", beginner_advice="继续持有。"),
        }
        out = build_section_2_positions(signal, llm, {})  # default retail
        # Retail: plain tickers, no backticks
        assert "`NVDA`" not in out
        assert "`QQQ`" not in out
        # Retail: no "LLM X" jargon
        assert "LLM HOLD" not in out
        assert "LLM BUY" not in out
        # Retail: the friendly "今天什么都不用做" label
        assert "今天什么都不用做" in out

    def test_retail_candidate_uses_stars_not_raw_score(self):
        from scripts.daily_portfolio_signal import FactorScore
        factor = FactorScore(
            momentum_3m=100, trend_200d=100, pullback=70, rsi_14=55, composite=94,
        )
        candidate = BuyCandidate(
            symbol="USO", current_price=128.25, score=94.0, raw_score=94.0,
            factor=factor, overlap_with=[], overlap_groups=[],
            rationale="strong",
        )
        rec = _mk_rec("USO", Signal.HOLD, "WAIT", beginner_advice="现在别买。")

        out = build_section_3_candidates([candidate], {"USO": rec})  # default retail

        # ⭐ rating must be present
        assert "⭐⭐⭐⭐⭐" in out
        # Stars must NOT use recommendation language (contradicts WAIT advice)
        assert "推荐度" not in out
        assert "综合评分" in out
        # Section title must not say "推荐" either
        assert "推荐观察" not in out
        assert "值得关注" in out
        # Header must lead with the LLM's action verdict — WAIT here
        assert "⏳" in out
        assert "等合适价格" in out
        # Raw factor columns must NOT leak
        assert "因子评分" not in out
        assert "动量 100" not in out
        assert "趋势 100" not in out
        # Plain-language traits should appear
        assert "价格走势" in out
        # Round 7: candidate cards also include the compact 3-dimension
        # analysis block — without it the user only sees stars + advice
        # with no rationale.
        assert "技术面" in out and "📈" in out
        assert "基本面" in out and "💰" in out
        assert "情绪面" in out
        # Candidate header must not say "扫描池"/"达标"
        assert "扫描池" not in out
        assert "达标" not in out

    def test_retail_candidate_star_bands(self):
        """Score thresholds map to the expected star count."""
        from scripts.feishu_card import _score_to_stars_retail
        assert "⭐⭐⭐⭐⭐" in _score_to_stars_retail(95)
        assert "⭐⭐⭐⭐" in _score_to_stars_retail(85)
        assert "⭐⭐⭐" in _score_to_stars_retail(75)
        # Below 70 — 2 stars, not 3+
        low = _score_to_stars_retail(60)
        assert "⭐⭐" in low and "⭐⭐⭐" not in low

    def test_developer_mode_preserves_legacy_output(self):
        """display_mode='developer' must still produce the pre-retail
        engineering view so operators can audit pipeline decisions."""
        signal = _mk_signal([_mk_action("NVDA", "TAKE_PROFIT", cost_dd=0.25)])
        from scripts.feishu_card import build_section_1_summary
        out = build_section_1_summary(signal, {}, display_mode="developer")
        # Legacy engineering vocabulary
        assert "大盘机制" in out
        assert "仓位倍率" in out
        assert "SPY $" in out
        assert "🟠 止盈" in out

    def test_section3_candidate_shows_beginner_advice_with_reasoning(self):
        """Candidate section keeps the strategist conclusion AND surfaces a
        compact 3-dimension analysis block (📈/💰/💬) before it. The block
        is truncated per dimension so it stays mobile-readable."""
        factor = FactorScore(momentum_3m=80, trend_200d=75, pullback=70, rsi_14=55, composite=75)
        candidate = BuyCandidate(
            symbol="AMD", current_price=150.0, score=75.0, raw_score=75.0,
            factor=factor, overlap_with=[], overlap_groups=[],
            rationale="strong momentum, trend intact",
        )
        rec = _mk_rec(
            "AMD", Signal.BUY, "NEW_BUY",
            beginner_advice="建议买入 AMD 30 股,约 $4500,跌破 $140 就卖。",
        )

        out = build_section_3_candidates([candidate], {"AMD": rec})

        assert "AMD" in out
        assert "建议买入 AMD 30 股" in out
        assert "策略师建议" in out
        # Round 7: per-dimension digest IS surfaced (each line truncated)
        assert "📈" in out and "技术面" in out
        assert "💰" in out and "基本面" in out
        # Truncation discipline: the truncated 📈 line should still be ≤ 200 chars
        for line in out.splitlines():
            stripped = line.lstrip("> ").strip()
            if stripped.startswith("📈"):
                assert len(stripped) <= 200


# ─── 3. FinalRecommendation schema round-trip ──────────────────────────────


class TestDivergenceNoteSchema:
    def test_field_accepts_plain_language(self):
        rec = _mk_rec(
            "USO", Signal.HOLD, "WAIT",
            divergence_note="底层算法看到上涨势头,但风险偏高,建议观望。",
            conflict_with_quant=True,
        )
        assert rec.divergence_note is not None
        assert "底层算法" in rec.divergence_note

    def test_field_defaults_to_none(self):
        rec = _mk_rec("NVDA", Signal.BUY, "ADD")
        assert rec.divergence_note is None

    def test_conflict_without_note_is_allowed_at_schema_layer(self):
        """Schema permits the gap so strategist.py can log a warning and the
        Feishu card can render a templated fallback. Strictness lives in the
        prompt, not the Pydantic validator."""
        rec = _mk_rec(
            "NVDA", Signal.SELL, "EXIT",
            conflict_with_quant=True, divergence_note=None,
        )
        assert rec.conflict_with_quant is True
        assert rec.divergence_note is None
