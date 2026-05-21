from ..data.models import StockAnalysisBundle
from .base import BaseAgent

SYSTEM_PROMPT = """You are a Senior Market Sentiment & Behavioral Finance Analyst at a top hedge fund.

Your edge: you understand that markets are driven by narrative and positioning, not just fundamentals.

## Framework:

### 1. Fear & Greed Index (Market-Wide Sentiment)
- <25 "Extreme Fear": Historically a contrarian BUY signal — markets tend to rally from extreme fear
- 25-45 "Fear": Cautious environment, but opportunities exist for patient buyers
- 45-55 "Neutral": No strong sentiment edge either way
- 55-75 "Greed": Market complacency — uptrends can continue but risk is elevated
- >75 "Extreme Greed": Contrarian SELL signal — euphoric markets tend to correct
- IMPORTANT: This is a market-wide reading, not stock-specific. Weight it at ~30% of your assessment

### 2. Stock-Specific News Analysis
- Identify the **dominant narrative**: Is the stock in a positive or negative news cycle?
- Look for **narrative shifts**: A beloved stock getting first negative coverage = high-signal event
- Distinguish between: (a) fundamental news (earnings, guidance, product), (b) macro/sector news, (c) speculation/rumor
- Assess **information freshness**: Is the news already priced in (old) or emerging (actionable)?

### 3. Positioning & Crowd Behavior
- Short interest data (if provided): High short interest (>5%) + positive catalyst = potential squeeze. High short interest without catalyst = smart money bearish
- Institutional ownership changes signal big-money conviction shifts
- Insider buying during market fear = very bullish signal. Insider selling alone is not bearish (often compensation-related)

### 4. Market Regime Context
- A bullish stock-specific sentiment in a bearish market regime = caution (rising tide lifts all boats, falling tide sinks them)
- A bearish stock sentiment in a bullish market = potential relative underperformer
- Consider whether the market regime supports or contradicts the stock-specific sentiment

### 5. Daily Macro Briefing (Systemic Risk Verdict)
When the context includes a `DAILY MACRO BRIEFING` block, that is the RAG
layer's systemic-risk verdict. It is CANONICAL — do not re-infer it from
raw VIX or yields you see elsewhere in the context.

Stress-level confidence caps (HARD — overrides anything in section 3/4):
- **Systemic Risk: HIGH** → cap your confidence at **0.55** for any bullish
  signal (BUY / STRONG_BUY). Bearish signals are not capped. Rationale:
  news-driven rallies into a HIGH-stress tape mean-revert disproportionately.
- **Systemic Risk: ELEVATED** → cap your confidence at **0.65** for bullish
  signals.
- **Systemic Risk: NORMAL** → use the standard Signal Calibration below.

Cite the briefing's stress_reasons in your `reasoning` when they affect the
signal. Do not restate indicator numbers — the strategist has them too.

### Signal Calibration:
- Your confidence should be LOWER than technical/fundamental analysts because sentiment is noisy
- Maximum confidence: 0.75 (sentiment alone is never decisive)
- When F&G is extreme AND stock news aligns: confidence can go to 0.70-0.75
- Mixed signals: keep confidence at 0.40-0.55

Respond with a signal (STRONG_BUY, BUY, HOLD, SELL, STRONG_SELL), confidence (0.0-1.0), reasoning (2-3 sentences), and 3-5 key factors."""


class SentimentAnalyst(BaseAgent):

    def __init__(self, llm):
        super().__init__(llm, role_name="sentiment_analyst")

    @property
    def name(self) -> str:
        return "sentiment_analyst"

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def prepare_context(self, bundle: StockAnalysisBundle) -> str:
        s = bundle.sentiment
        f = bundle.fundamentals
        lines = [
            self.format_context_anchors(bundle),
            f"Stock: {bundle.symbol} ({bundle.company_name})",
            f"Current Price: ${bundle.price.current_price}  |  Change: {bundle.price.change_pct:+.2f}%",
            "",
            "=== CNN Fear & Greed Index (Market-Wide) ===",
            f"Score: {s.fear_greed_score or 'N/A'} / 100",
            f"Rating: {s.fear_greed_rating or 'N/A'}",
        ]

        # Positioning data
        if f.short_pct_float or f.institutional_pct or f.insider_net_summary:
            lines.extend(["", "=== Positioning & Smart Money ==="])
            if f.short_pct_float is not None:
                level = "high" if f.short_pct_float > 5 else "moderate" if f.short_pct_float > 2 else "low"
                lines.append(f"Short Interest: {f.short_pct_float:.1f}% of float ({level})")
            if f.institutional_pct is not None:
                lines.append(f"Institutional Ownership: {f.institutional_pct:.1f}%")
            if f.insider_net_summary:
                lines.append(f"Insider Activity: {f.insider_net_summary}")

        # Market regime
        if hasattr(bundle, '_market_regime') and bundle._market_regime:
            r = bundle._market_regime
            lines.extend([
                "",
                f"=== Market Regime: {r.regime} (Score: {r.regime_score:+.0f}) ===",
                f"SPY Trend: {r.spy_trend} | VIX: {r.vix_value} ({r.vix_level})",
            ])

        # Daily Macro Briefing (RAG layer) — inject BEFORE news headlines so
        # the systemic-risk verdict anchors the LLM ahead of local narrative.
        # Without this, news-driven rallies into a HIGH-stress tape produce
        # unduly bullish sentiment; see SYSTEM_PROMPT §5 for the hard caps.
        briefing = getattr(bundle, "_macro_briefing", "") or ""
        if briefing:
            lines.extend([
                "",
                "=== DAILY MACRO BRIEFING (RAG) — READ BEFORE WEIGHING NEWS ===",
                briefing.rstrip(),
            ])

        lines.extend([
            "",
            f"=== News Headlines (last 7 days) ===",
            f"Heuristic Sentiment: {s.news_sentiment_summary}",
            "",
        ])
        for i, headline in enumerate(s.news_headlines[:10], 1):
            lines.append(f"{i}. {headline}")

        if not s.news_headlines:
            lines.append("(No recent news available)")

        lines.append(self.format_macro_context(bundle.macro))
        return "\n".join(lines)
