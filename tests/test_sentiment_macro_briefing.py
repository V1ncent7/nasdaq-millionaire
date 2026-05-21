"""Regression tests: sentiment agent must ingest the Macro-RAG briefing.

Until now the Macro-RAG briefing (`_macro_briefing`, built by
`src/rag/context_builder.py`) was routed ONLY to ChiefStrategist and
RiskManager. Sentiment, Technical, and Fundamental received a thin
numerical snapshot (`format_macro_context`) but not the systemic-risk
verdict or the stress reasons.

This hurts analysis quality: a news-driven rally + VIX spiking means
sentiment should *cap* its bullishness, but without the briefing the
agent anchors on the local headline and emits high-confidence BUY.

These tests enforce the fix for the sentiment agent. (Technical +
Fundamental are on the backlog, same pattern.)
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest

from src.agents.sentiment import SYSTEM_PROMPT, SentimentAnalyst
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
            trailing_pe=70.0,
            beta=1.6,
        ),
        technicals=TechnicalIndicators(
            symbol="NVDA",
            current_price=800.0,
            rsi_14=65.0,
        ),
        sentiment=SentimentData(
            fear_greed_score=62,
            fear_greed_rating="Greed",
            news_headlines=[
                "NVIDIA guides Q3 higher on AI demand",
                "Major cloud customer expands GPU order",
                "Regulatory probe into chip exports",
            ],
            news_sentiment_summary="mixed: bullish on product, bearish on regulation",
        ),
        macro=MacroData(
            fed_funds_rate=5.25,
            cpi_yoy=3.1,
            unemployment=3.8,
            gdp_growth=2.0,
            ten_year_yield=4.3,
            vix=28.0,
        ),
    )


_SAMPLE_BRIEFING = (
    "## Daily Macro Briefing\n"
    "\n"
    "### 🚨 Systemic Risk: **HIGH** — defensive posture required\n"
    "\n"
    "- VIX at 28.0 (+31% over 30d) — market pricing rising tail risk\n"
    "- 10Y2Y spread -0.45pp — yield curve inverted\n"
    "\n"
    "### Indicators (current · 30d change · trend)\n"
    "\n"
    "| Indicator | Current | 30d Δ | Trend |\n"
    "|---|---|---|---|\n"
    "| VIX | 28.00 | +6.50 (+30.2%) | rising ↑ |\n"
    "\n"
    "_Data quality: full; fetched 2026-04-24 07:00_\n"
)


@pytest.mark.unit
def test_briefing_appears_in_sentiment_context_when_present():
    agent = SentimentAnalyst(llm=None)
    bundle = _mk_bundle()
    bundle._macro_briefing = _SAMPLE_BRIEFING  # type: ignore[attr-defined]

    context = agent.prepare_context(bundle)

    assert "DAILY MACRO BRIEFING" in context, (
        "sentiment context must include a briefing header when _macro_briefing is set"
    )
    assert "Systemic Risk: **HIGH**" in context, (
        "briefing narrative must survive into the sentiment context"
    )
    assert "VIX at 28.0" in context, (
        "stress reasons must survive into the sentiment context"
    )


@pytest.mark.unit
def test_sentiment_context_without_briefing_still_renders():
    """Back-compat: no attribute → no crash, no briefing section."""
    agent = SentimentAnalyst(llm=None)
    bundle = _mk_bundle()
    # deliberately do NOT set _macro_briefing

    context = agent.prepare_context(bundle)

    assert "DAILY MACRO BRIEFING" not in context
    # core content still present
    assert "NVDA" in context
    assert "Fear & Greed" in context
    assert "News Headlines" in context


@pytest.mark.unit
def test_briefing_empty_string_treated_as_absent():
    """An empty briefing string must not inject an empty section."""
    agent = SentimentAnalyst(llm=None)
    bundle = _mk_bundle()
    bundle._macro_briefing = ""  # type: ignore[attr-defined]

    context = agent.prepare_context(bundle)

    assert "DAILY MACRO BRIEFING" not in context


@pytest.mark.unit
def test_briefing_precedes_news_headlines_for_anchoring():
    """Ordering matters: sentiment must read the systemic-risk verdict
    BEFORE scanning stock-specific news, otherwise the news anchors the
    LLM's conclusion before macro can calibrate it down."""
    agent = SentimentAnalyst(llm=None)
    bundle = _mk_bundle()
    bundle._macro_briefing = _SAMPLE_BRIEFING  # type: ignore[attr-defined]

    context = agent.prepare_context(bundle)
    briefing_pos = context.find("DAILY MACRO BRIEFING")
    news_pos = context.find("News Headlines")

    assert briefing_pos != -1 and news_pos != -1
    assert briefing_pos < news_pos, (
        "briefing must appear before news headlines so LLM anchors on "
        "macro stress verdict, not local news narrative"
    )


@pytest.mark.unit
def test_system_prompt_declares_stress_cap_rule():
    """The sentiment system prompt must spell out a concrete calibration
    rule that ties briefing stress level to max confidence."""
    # Any of these equivalent phrasings is acceptable.
    anchors = (
        "Systemic Risk",
        "HIGH",
        "cap",
    )
    for anchor in anchors:
        assert anchor in SYSTEM_PROMPT, (
            f"missing stress-cap anchor in sentiment SYSTEM_PROMPT: {anchor!r}"
        )
