"""Regression tests: technical analyst must ingest the Macro-RAG briefing.

Round N-1 routed the briefing to the sentiment agent (commit c3e1d6c).
This round closes the same gap for the technical analyst — same pattern,
same failure mode: technical breakouts into a HIGH-stress tape fail more
often than the raw RSI/MACD signal would suggest.
"""
from __future__ import annotations

import pytest

from src.agents.technical import SYSTEM_PROMPT, TechnicalAnalyst
from src.data.models import (
    FundamentalData,
    MacroData,
    PriceData,
    SentimentData,
    StockAnalysisBundle,
    TechnicalIndicators,
)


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
            history_csv="2026-04-20,795,800,790,798,50000000",
        ),
        fundamentals=FundamentalData(symbol="NVDA", beta=1.6),
        technicals=TechnicalIndicators(
            symbol="NVDA",
            current_price=800.0,
            rsi_14=65.0,
            macd=2.0,
            macd_signal=1.5,
            macd_histogram=0.5,
            bb_upper=820.0,
            bb_middle=800.0,
            bb_lower=780.0,
            sma_20=795.0,
            sma_50=780.0,
            ema_12=805.0,
            ema_26=790.0,
        ),
        sentiment=SentimentData(fear_greed_score=55, fear_greed_rating="Greed"),
        macro=MacroData(vix=28.0, fed_funds_rate=5.25),
    )


_BRIEFING = (
    "## Daily Macro Briefing\n"
    "### 🚨 Systemic Risk: **HIGH** — defensive posture required\n"
    "- VIX at 28.0 (+31% over 30d)\n"
    "- 10Y2Y spread -0.45pp\n"
)


@pytest.mark.unit
def test_technical_context_includes_briefing_when_present():
    agent = TechnicalAnalyst(llm=None)
    bundle = _mk_bundle()
    bundle._macro_briefing = _BRIEFING  # type: ignore[attr-defined]

    ctx = agent.prepare_context(bundle)
    assert "DAILY MACRO BRIEFING" in ctx
    assert "Systemic Risk: **HIGH**" in ctx
    assert "VIX at 28.0" in ctx


@pytest.mark.unit
def test_technical_context_back_compat_without_briefing():
    agent = TechnicalAnalyst(llm=None)
    bundle = _mk_bundle()

    ctx = agent.prepare_context(bundle)
    assert "DAILY MACRO BRIEFING" not in ctx
    assert "NVDA" in ctx
    assert "Technical Indicators" in ctx


@pytest.mark.unit
def test_technical_context_empty_briefing_treated_as_absent():
    agent = TechnicalAnalyst(llm=None)
    bundle = _mk_bundle()
    bundle._macro_briefing = ""  # type: ignore[attr-defined]

    ctx = agent.prepare_context(bundle)
    assert "DAILY MACRO BRIEFING" not in ctx


@pytest.mark.unit
def test_technical_briefing_precedes_price_history_for_anchoring():
    """Briefing must appear BEFORE the 60-day price history, so the LLM
    anchors on systemic risk before scanning for local breakouts."""
    agent = TechnicalAnalyst(llm=None)
    bundle = _mk_bundle()
    bundle._macro_briefing = _BRIEFING  # type: ignore[attr-defined]

    ctx = agent.prepare_context(bundle)
    briefing_pos = ctx.find("DAILY MACRO BRIEFING")
    history_pos = ctx.find("Recent Price History")
    assert briefing_pos != -1 and history_pos != -1
    assert briefing_pos < history_pos, (
        "briefing must anchor before price history block"
    )


@pytest.mark.unit
def test_technical_system_prompt_declares_stress_breakout_rule():
    """System prompt must encode the regime-aware breakout rule."""
    for anchor in ("Systemic Risk", "HIGH", "breakout"):
        assert anchor in SYSTEM_PROMPT, (
            f"missing stress-breakout anchor in technical SYSTEM_PROMPT: {anchor!r}"
        )
