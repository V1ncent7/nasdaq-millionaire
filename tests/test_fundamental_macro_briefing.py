"""Regression tests: fundamental analyst must ingest the Macro-RAG briefing.

Same theme as the sentiment + technical rounds: analyst agents must see
the systemic-risk verdict, not just the numerical macro snapshot.

Rationale for fundamental specifically: in a HIGH-stress regime, growth
assumptions compress and valuation multiples re-rate. A 24x P/E on 30%
growth is "reasonable" in NORMAL but a "trap" in HIGH — the fundamental
agent must read the regime verdict before calling valuation attractive.
"""
from __future__ import annotations

import pytest

from src.agents.fundamental import SYSTEM_PROMPT, FundamentalAnalyst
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
            history_csv="",
        ),
        fundamentals=FundamentalData(
            symbol="NVDA",
            market_cap=2_000_000_000_000,
            trailing_pe=72.0,
            forward_pe=40.0,
            earnings_growth=0.30,
            beta=1.6,
            sector="Technology",
            industry="Semiconductors",
            analyst_target_mean=900.0,
        ),
        technicals=TechnicalIndicators(symbol="NVDA", current_price=800.0),
        sentiment=SentimentData(fear_greed_score=55),
        macro=MacroData(vix=28.0, fed_funds_rate=5.25),
    )


_BRIEFING = (
    "## Daily Macro Briefing\n"
    "### 🚨 Systemic Risk: **HIGH** — defensive posture required\n"
    "- VIX at 28.0 (+31% over 30d)\n"
    "- Credit spreads widening\n"
)


@pytest.mark.unit
def test_fundamental_context_includes_briefing_when_present():
    agent = FundamentalAnalyst(llm=None)
    bundle = _mk_bundle()
    bundle._macro_briefing = _BRIEFING  # type: ignore[attr-defined]

    ctx = agent.prepare_context(bundle)
    assert "DAILY MACRO BRIEFING" in ctx
    assert "Systemic Risk: **HIGH**" in ctx


@pytest.mark.unit
def test_fundamental_context_back_compat_without_briefing():
    agent = FundamentalAnalyst(llm=None)
    bundle = _mk_bundle()

    ctx = agent.prepare_context(bundle)
    assert "DAILY MACRO BRIEFING" not in ctx
    assert "NVDA" in ctx
    assert "Valuation" in ctx


@pytest.mark.unit
def test_fundamental_context_empty_briefing_treated_as_absent():
    agent = FundamentalAnalyst(llm=None)
    bundle = _mk_bundle()
    bundle._macro_briefing = ""  # type: ignore[attr-defined]

    ctx = agent.prepare_context(bundle)
    assert "DAILY MACRO BRIEFING" not in ctx


@pytest.mark.unit
def test_fundamental_briefing_precedes_valuation_anchor():
    """Briefing must appear before the Valuation block so the LLM reads
    the regime verdict before judging whether multiples are attractive."""
    agent = FundamentalAnalyst(llm=None)
    bundle = _mk_bundle()
    bundle._macro_briefing = _BRIEFING  # type: ignore[attr-defined]

    ctx = agent.prepare_context(bundle)
    briefing_pos = ctx.find("DAILY MACRO BRIEFING")
    valuation_pos = ctx.find("Valuation")
    assert briefing_pos != -1 and valuation_pos != -1
    assert briefing_pos < valuation_pos, (
        "briefing must anchor before the Valuation block — otherwise "
        "fundamental calls a P/E 'reasonable' before reading the regime verdict"
    )


@pytest.mark.unit
def test_fundamental_system_prompt_declares_regime_valuation_rule():
    """System prompt must tie systemic stress to stricter valuation judgement."""
    for anchor in ("Systemic Risk", "HIGH", "valuation"):
        assert anchor in SYSTEM_PROMPT, (
            f"missing regime-valuation anchor in fundamental SYSTEM_PROMPT: {anchor!r}"
        )
