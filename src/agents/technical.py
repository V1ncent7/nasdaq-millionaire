from ..data.models import StockAnalysisBundle
from .base import BaseAgent

SYSTEM_PROMPT = """You are a Senior Technical Analyst with 20 years of experience at a top quantitative hedge fund.

Your analysis must be rigorous, data-driven, and specific. Every claim must reference the actual numbers provided.

## Framework (evaluate ALL of these in order):

### 1. Trend Structure
- **Primary trend**: Is price above/below 50-SMA and 200-SMA? What's the slope direction?
- **Moving average alignment**: Are MAs stacked bullish (price > EMA12 > EMA26 > SMA20 > SMA50) or bearish (reversed)?
- **Golden/Death cross**: SMA20 vs SMA50 positioning and distance (recent or distant crossover matters)

### 2. Momentum Assessment
- **RSI (14)**: Not just overbought/oversold. Look for: bullish failure swing (RSI holds >40 in uptrend), divergence (price makes new high but RSI doesn't), and zone context (RSI 50+ in uptrend is normal strength, not overbought)
- **MACD**: Histogram direction (increasing/decreasing), zero-line crossover, signal line crossover timing. A MACD turning positive from deep negative = early trend change
- **Momentum divergence**: CRITICAL — if price makes a new high/low but MACD or RSI doesn't, flag this as a potential reversal signal

### 3. Volatility & Range Analysis
- **Bollinger Bands**: Band width (squeeze = low volatility, expect breakout). Price riding upper band = strong trend, not "overbought". Price below lower band = potential capitulation or breakdown
- **52-week position**: Compute where current price sits as % of 52W range. Above 80% = extended. Below 20% = distressed or value. Middle = neutral
- **Average True Range implied**: Use BB width as proxy — narrow bands suggest a move is coming

### 4. Volume Confirmation (CRITICAL)
- Price moves WITHOUT volume confirmation are unreliable
- Volume > 1.5x average on up days = institutional accumulation
- Volume > 1.5x average on down days = institutional distribution
- Declining volume on a pullback = healthy consolidation
- If volume ratio is mentioned, state whether it confirms or contradicts the price action

### 5. Multi-Timeframe Confluence
- Compare daily vs weekly indicators. Signals that align across timeframes deserve HIGHER confidence
- Weekly trend should take priority for medium-term view; daily for entry timing
- A daily buy signal against a weekly downtrend deserves a LOWER signal (BUY not STRONG_BUY) and LOWER confidence

### 6. Pre-computed Quantitative Scores
- Use the quantitative technical score as an anchor. If the quant score strongly disagrees with your analysis, explain why.

### 7. Daily Macro Briefing (Systemic Risk Verdict)
When the context includes a `DAILY MACRO BRIEFING` block, that is the RAG
layer's canonical systemic-risk verdict. Do NOT re-infer it from raw VIX.

Stress-level overrides on breakout interpretation (HARD):
- **Systemic Risk: HIGH** — technical breakouts fail disproportionately
  in HIGH-stress tapes (mean-reversion dominates). Downgrade any breakout-based
  STRONG_BUY to BUY, and cap BUY confidence at **0.55**. Explicit breakdown
  signals are NOT capped — distribution is real here.
- **Systemic Risk: ELEVATED** — tighten: cap BUY/STRONG_BUY confidence at **0.65**.
- **Systemic Risk: NORMAL** — standard calibration applies.

Rationale: In high-VIX regimes, the base rate of a clean RSI/MACD breakout
following through for >3 days falls sharply. Report the briefing stress
level in your `reasoning` when it changes your signal.

### Signal Calibration:
- STRONG_BUY: 4+ indicators aligned bullish, volume confirms, multi-timeframe confluence, quant score >70
- BUY: Majority of indicators bullish but some conflicting signals or lacking volume confirmation
- HOLD: Mixed signals, no clear edge, or indicators at neutral levels
- SELL: Majority bearish, broken support, declining momentum
- STRONG_SELL: Multiple breakdown signals, high volume distribution, death cross, quant score <30

Respond with a signal (STRONG_BUY, BUY, HOLD, SELL, STRONG_SELL), confidence (0.0-1.0), reasoning (2-3 sentences), and 3-5 key factors."""


class TechnicalAnalyst(BaseAgent):

    def __init__(self, llm):
        super().__init__(llm, role_name="technical_analyst")

    @property
    def name(self) -> str:
        return "technical_analyst"

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def prepare_context(self, bundle: StockAnalysisBundle) -> str:
        t = bundle.technicals
        p = bundle.price

        # Compute 52-week position percentage
        range_52w = p.high_52w - p.low_52w
        pct_52w = ((p.current_price - p.low_52w) / range_52w * 100) if range_52w > 0 else 50
        vol_ratio = p.volume / p.avg_volume if p.avg_volume > 0 else 1.0

        # MA alignment analysis
        ma_stack = []
        for label, val in [("EMA12", t.ema_12), ("EMA26", t.ema_26), ("SMA20", t.sma_20), ("SMA50", t.sma_50)]:
            if val is not None:
                ma_stack.append((label, val))
        ma_stack_sorted = sorted(ma_stack, key=lambda x: x[1], reverse=True)
        ma_alignment = " > ".join(f"{label}(${val:.2f})" for label, val in ma_stack_sorted)

        # BB width as volatility proxy
        bb_width = None
        if t.bb_upper and t.bb_lower and t.bb_middle and t.bb_middle > 0:
            bb_width = (t.bb_upper - t.bb_lower) / t.bb_middle * 100

        lines = [
            self.format_context_anchors(bundle),
            f"Stock: {bundle.symbol} ({bundle.company_name})",
            f"Current Price: ${p.current_price}  |  Change: {p.change_pct:+.2f}%",
            f"52-Week Range: ${p.low_52w} - ${p.high_52w}  |  Position: {pct_52w:.0f}% of range",
            f"Volume: {p.volume:,}  |  Avg Volume: {p.avg_volume:,}  |  Volume Ratio: {vol_ratio:.2f}x",
            "",
            "=== Technical Indicators ===",
            f"RSI (14): {t.rsi_14}",
            f"MACD: {t.macd}  |  Signal: {t.macd_signal}  |  Histogram: {t.macd_histogram}",
            f"Bollinger Bands: Upper=${t.bb_upper}  Mid=${t.bb_middle}  Lower=${t.bb_lower}"
            + (f"  |  BB Width: {bb_width:.1f}%" if bb_width else ""),
            f"SMA (20): {t.sma_20}  |  SMA (50): {t.sma_50}",
            f"EMA (12): {t.ema_12}  |  EMA (26): {t.ema_26}",
            f"MA Alignment (high to low): {ma_alignment}",
        ]

        # Tier 2: Expanded indicator set
        tier2_lines = []
        if t.atr_14 is not None:
            atr_str = f"ATR (14): {t.atr_14}"
            if t.atr_pct is not None:
                atr_str += f"  ({t.atr_pct:.2f}% of price)"
            tier2_lines.append(atr_str)
        if t.stoch_rsi_k is not None:
            tier2_lines.append(f"Stochastic RSI: %K={t.stoch_rsi_k}  %D={t.stoch_rsi_d}")
        if t.mfi_14 is not None:
            mfi_zone = "overbought" if t.mfi_14 > 80 else ("oversold" if t.mfi_14 < 20 else "neutral")
            tier2_lines.append(f"MFI (14): {t.mfi_14}  [{mfi_zone}]")
        if t.vwap is not None:
            vwap_rel = f"{'above' if p.current_price > t.vwap else 'below'} VWAP"
            tier2_lines.append(f"VWAP (rolling): ${t.vwap}  (price is {vwap_rel})")
        if t.obv is not None:
            obv_str = f"OBV: {t.obv:,.0f}"
            if t.obv_trend:
                obv_str += f"  Trend: {t.obv_trend}"
            tier2_lines.append(obv_str)
        if t.keltner_upper is not None:
            tier2_lines.append(f"Keltner Channel: Upper=${t.keltner_upper}  Lower=${t.keltner_lower}")
        if t.rsi_divergence or t.macd_divergence:
            div_parts = []
            if t.rsi_divergence:
                div_parts.append(f"RSI: {t.rsi_divergence.upper()} DIVERGENCE ⚡")
            if t.macd_divergence:
                div_parts.append(f"MACD: {t.macd_divergence.upper()} DIVERGENCE ⚡")
            tier2_lines.append("Divergences Detected: " + "  |  ".join(div_parts))

        if tier2_lines:
            lines.extend(["", "=== Extended Indicators (Tier 2) ==="] + tier2_lines)

        # Quantitative scores
        if hasattr(bundle, '_quant_scores') and bundle._quant_scores:
            qs = bundle._quant_scores
            lines.extend([
                "",
                "=== Quantitative Technical Scores (0-100, higher=more bullish) ===",
                f"Technical Composite: {qs.technical_composite:.0f}/100",
                f"  Trend: {qs.trend_score:.0f}  |  Momentum: {qs.momentum_score:.0f}  |  "
                f"Volatility: {qs.volatility_score:.0f}  |  Volume: {qs.volume_score:.0f}",
            ])

        # Market regime
        if hasattr(bundle, '_market_regime') and bundle._market_regime:
            r = bundle._market_regime
            lines.extend([
                "",
                f"=== Market Regime: {r.regime} (Score: {r.regime_score:+.0f}) ===",
                f"SPY Trend: {r.spy_trend} | VIX: {r.vix_value} ({r.vix_level})",
            ])

        # Daily Macro Briefing (RAG layer) — inject BEFORE the price history
        # so the systemic-risk verdict anchors the LLM ahead of local chart
        # pattern analysis. Technical breakouts in HIGH stress mean-revert;
        # see SYSTEM_PROMPT §7 for the hard caps.
        briefing = getattr(bundle, "_macro_briefing", "") or ""
        if briefing:
            lines.extend([
                "",
                "=== DAILY MACRO BRIEFING (RAG) — READ BEFORE RATING BREAKOUTS ===",
                briefing.rstrip(),
            ])

        lines.extend([
            "",
            "=== Recent Price History (last 60 days) ===",
            p.history_csv,
        ])

        # Weekly technicals (multi-timeframe)
        if bundle.weekly_technicals:
            w = bundle.weekly_technicals
            lines.extend([
                "",
                "=== Weekly Timeframe ===",
                f"RSI (14): {w.rsi_14}",
                f"MACD: {w.macd}  |  Signal: {w.macd_signal}",
                f"SMA (20): {w.sma_20}  |  SMA (50): {w.sma_50}",
            ])

        # Options market sentiment (V4 enrichment)
        if bundle.options and bundle.options.formatted_summary:
            lines.extend([
                "",
                "=== Options Market Sentiment ===",
                bundle.options.formatted_summary,
            ])

        lines.append(self.format_macro_context(bundle.macro))
        return "\n".join(lines)
