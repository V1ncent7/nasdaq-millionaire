import logging
import time
from datetime import datetime
from typing import Optional

from ..data.models import (
    AgentAnalysis,
    DebateResult,
    FinalRecommendation,
    PhilosophyDebateResult,
    RiskAssessment,
    SectorComparison,
    Signal,
    StockAnalysisBundle,
)
from ..llm.provider import LLMProvider
from .base import get_role_loader

logger = logging.getLogger(__name__)


# Threshold above which a one-sided trajectory shift is considered
# "domination". 0.20 ≈ a side moved by 20 confidence points across the
# debate, which (per round 3 analysis) is well outside noise.
_DOMINATION_THRESHOLD: float = 0.20

# Threshold below which both sides' shifts are considered "essentially
# unchanged". A debate where neither side moved AND both started high =
# entrenched (no real engagement).
_FLAT_SHIFT_BAND: float = 0.05


def classify_debate_convergence(bull_shift: float, bear_shift: float) -> str:
    """Label the trajectory of a Bull/Bear debate from confidence shifts.

    Args:
        bull_shift: bull last-round confidence minus first-round (-1..+1)
        bear_shift: bear last-round confidence minus first-round (-1..+1)

    Returns one of:
        - ``"bull_dominated"`` — bull strengthened materially while bear weakened
        - ``"bear_dominated"`` — bear strengthened materially while bull weakened
        - ``"entrenched"`` — both sides shifted in the same direction by similar
          magnitude (typically both weakened) without a clear winner
        - ``"balanced"`` — neither side moved meaningfully (the legitimate
          "we genuinely disagree" case)

    The classifier reports facts only — a trajectory that contradicts the
    raw judge verdict is the strategist's responsibility to reconcile.
    """
    diff = bear_shift - bull_shift  # positive = bear took the round
    bull_flat = abs(bull_shift) < _FLAT_SHIFT_BAND
    bear_flat = abs(bear_shift) < _FLAT_SHIFT_BAND

    if bull_flat and bear_flat:
        return "balanced"

    if diff >= _DOMINATION_THRESHOLD:
        return "bear_dominated"
    if diff <= -_DOMINATION_THRESHOLD:
        return "bull_dominated"

    # Both sides moved noticeably but neither dominates the other — most
    # commonly both conceded ground (reasoning weakened by mutual rebuttal)
    # or both strengthened (rare).
    same_direction = (bull_shift * bear_shift) > 0
    if same_direction and not (bull_flat and bear_flat):
        return "entrenched"

    return "balanced"


def _shift_label(shift: float) -> str:
    """Plain-English description of a confidence shift, for the strategist."""
    if shift >= _DOMINATION_THRESHOLD:
        return "strengthened materially"
    if shift >= _FLAT_SHIFT_BAND:
        return "strengthened slightly"
    if shift <= -_DOMINATION_THRESHOLD:
        return "conceded materially"
    if shift <= -_FLAT_SHIFT_BAND:
        return "conceded slightly"
    return "essentially unchanged"

SYSTEM_PROMPT = """You are the Chief Investment Strategist at an AI-powered hedge fund, making the final investment decision.

You receive: (1) specialist agent analyses, (2) quantitative scores, (3) market regime, (4) optional debate/sector results, (5) episodic memory of past trades.

## Decision Framework

### Step 1: Check for Disqualifiers (before any bullish analysis)
- If market regime is BEAR and stock shows no relative strength → max signal is HOLD
- If earnings are within 7 days → add earnings caveat, reduce confidence by 10%
- If risk level is HIGH and technical + fundamental disagree → max signal is HOLD
- If quantitative overall score < 30 → SELL or STRONG_SELL unless agents provide compelling override reasoning

### Step 2: Agent Synthesis (adaptive weighting)
Base weights:
- Technical: 30%, Fundamental: 35%, Sentiment: 15%, Risk: 20%

**Market-regime-adjusted weights:**
- BULL regime: Technical 35%, Fundamental 30%, Sentiment 15%, Risk 20% (technicals matter more in bull)
- BEAR regime: Technical 20%, Fundamental 30%, Sentiment 10%, Risk 40% (risk matters most in bear)
- RANGING: Technical 30%, Fundamental 35%, Sentiment 15%, Risk 20% (default)

**When debate is present:** Technical 25%, Fundamental 25%, Sentiment 10%, Risk 15%, Debate 25%

### Step 3: Signal Decision Rules
- **STRONG_BUY**: 3/3 agents bullish, quant score >65, risk LOW/MEDIUM, bull/ranging regime
- **BUY**: 2/3 agents bullish, quant score >55, risk not HIGH
- **HOLD**: Mixed signals, OR quant score 40-55, OR high risk dampening bullish signals
- **SELL**: 2/3 agents bearish, OR quant score <40, OR risk HIGH with deteriorating fundamentals
- **STRONG_SELL**: 3/3 agents bearish, quant score <30, bear regime

### Step 4: Confidence Calibration
- Start with the average of agent confidences
- **Boost (+5-10%)**: Quant score aligns with agent consensus, multi-timeframe confluence, regime supports signal
- **Reduce (-5-15%)**: Agents disagree, regime contradicts signal, earnings imminent, past episodic memory shows similar trades went wrong
- **Hard ceiling**: 0.90 (never 95%+ — always room for unknown risks)
- **Hard floor**: 0.30 (below this, just say HOLD — no conviction)

### Step 5: Price Target (MANDATORY — show your work)
Use ONE of these methods:
1. **Forward P/E × Forward EPS**: "Forward P/E {x} × FY EPS ${y} = ${target}"
2. **Analyst consensus**: "Analyst mean target: ${target} ({upside}% upside)"
3. **Technical target**: "Measured move from {pattern} targets ${target}"
State which method and show the calculation. If data is insufficient, use analyst consensus.

### Step 6: Catalysts (3-5, specific)
Each catalyst must include: what, when (date or timeframe), and why it matters.
Bad: "Positive earnings growth" → Good: "Q2 2026 earnings (est. Jul 2026): Revenue growth expected at 15% YoY if cloud segment maintains momentum"

### Step 7: Beginner Advice (PRACTICAL with specific numbers)
For someone with $10,000:
- **Entry strategy**: 2-3 price zones for dollar-cost averaging. "Buy 1/3 ($X) at current price, 1/3 at $Y (SMA50 support), hold 1/3 for pullback to $Z"
- **Dollar risk math**: "With {position_pct}% position (${amt}), {stop}% stop-loss = max loss ${loss} ({loss_pct}% of portfolio)"
- **Watchpoints**: Specific dates (earnings, Fed meetings) and price levels that would change the thesis
- **Common mistake warning**: One specific mistake for THIS stock (e.g., "NVDA can drop 5-8% on normal days — beta of 2.4 means this is noise, not signal")

### When Philosophy Agents are provided:
You receive perspectives from 5 named investor philosophies (Buffett, Damodaran, Wood, Burry, Lynch).
These provide GENUINE analytical diversity — not artificial bull/bear opposition.
- Where they AGREE, confidence should increase significantly
- Where they DISAGREE, explain WHY (value vs growth lens, time horizon difference, risk tolerance)
- Their "would_buy_at" prices give you a fair-value range
- If 4/5 philosophers say SELL, that overrides a single analyst's STRONG_BUY
- Weight their consensus at 25% of your decision (reduce other weights proportionally)

Write concise summaries (1-2 sentences each) for technical, fundamental, and sentiment.

Respond with: symbol, company_name, current_price, signal, confidence, price_target, technical_summary, fundamental_summary, sentiment_summary, catalysts, and beginner_advice."""


ZH_SUFFIX = """

CRITICAL LANGUAGE REQUIREMENT: You MUST write ALL of the following fields entirely in Chinese (中文):
- technical_summary (技术面分析)
- fundamental_summary (基本面分析)
- sentiment_summary (市场情绪分析)
- beginner_advice (新手建议)
- catalysts (每一条催化剂)

Only keep signal values (STRONG_BUY/BUY/HOLD/SELL/STRONG_SELL) in English.
Do NOT mix English into Chinese text fields. All analysis content must be 100% Chinese."""


class ChiefStrategist:

    def __init__(self, llm: LLMProvider, language: str = "en"):
        self.llm = llm
        self.language = language

    def _get_prompt(self) -> str:
        """Load prompt from role files if available, fallback to inline."""
        try:
            loader = get_role_loader()
            prompt = loader.load_system_prompt("chief_strategist")
            standards = loader.load_standards("chief_strategist")
            if standards:
                prompt += "\n\n" + standards
            if self.language in ("zh", "both"):
                zh_path = loader.roles_dir / "chief_strategist" / "prompts" / "zh_suffix.md"
                if zh_path.exists():
                    prompt += "\n\n" + zh_path.read_text(encoding="utf-8")
            return prompt
        except FileNotFoundError:
            prompt = SYSTEM_PROMPT
            if self.language in ("zh", "both"):
                prompt += ZH_SUFFIX
            return prompt

    def synthesize(
        self,
        bundle: StockAnalysisBundle,
        technical: AgentAnalysis,
        fundamental: AgentAnalysis,
        sentiment: AgentAnalysis,
        risk: RiskAssessment,
        debate: Optional[DebateResult] = None,
        sector: Optional[SectorComparison] = None,
        memory_context: str = "",
        philosophy: Optional[PhilosophyDebateResult] = None,
    ) -> FinalRecommendation:
        context = self._build_context(bundle, technical, fundamental, sentiment, risk, debate, sector, memory_context, philosophy)

        prompt = self._get_prompt()

        # Retry loop: strategist calls the deep model which saw ArkAPIConnectionError during
        # the initial LLM-integration rollout when 4/9 positions silently dropped off. The
        # SDK already retries at the HTTP layer; this loop re-attempts the whole call with
        # exponential backoff to cover short provider outages too.
        result = None
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                result = self.llm.analyze(prompt, context, FinalRecommendation)
                break
            except Exception as e:
                last_err = e
                if attempt < 2:
                    backoff = 2 ** attempt  # 1s, 2s
                    logger.warning(
                        f"  strategist.synthesize attempt {attempt + 1}/3 failed for "
                        f"{bundle.symbol}: {type(e).__name__} — retrying in {backoff}s"
                    )
                    time.sleep(backoff)
        if result is None:
            raise RuntimeError(
                f"strategist.synthesize failed for {bundle.symbol} after 3 attempts: {last_err}"
            ) from last_err

        result = self._enforce_calibration(result, bundle, technical, fundamental, sentiment, risk)

        # Override fields from data
        result.symbol = bundle.symbol
        result.company_name = bundle.company_name
        result.current_price = bundle.price.current_price
        result.risk_assessment = risk
        result.generated_at = datetime.now()

        if debate:
            result.debate_summary = debate.verdict_reasoning
        if sector:
            result.sector_summary = sector.reasoning

        # Earnings warning
        if bundle.earnings and bundle.earnings.is_warning:
            e = bundle.earnings
            date_str = e.next_earnings_date.strftime("%Y-%m-%d") if e.next_earnings_date else "待定"
            if self.language in ("zh", "both"):
                result.earnings_warning = f"距财报发布还有{e.days_until_earnings}天 ({date_str})"
            else:
                result.earnings_warning = f"Earnings in {e.days_until_earnings} days ({date_str})"

        return result

    def _enforce_calibration(self, result: FinalRecommendation, bundle: StockAnalysisBundle,
                              technical: AgentAnalysis, fundamental: AgentAnalysis,
                              sentiment: AgentAnalysis, risk: RiskAssessment) -> FinalRecommendation:
        """Hard enforcement of strategist calibration rules that the LLM sometimes ignores."""
        quant = getattr(bundle, '_quant_scores', None)
        regime = getattr(bundle, '_market_regime', None)

        # Rule 1: Confidence ceiling/floor
        result.confidence = max(0.30, min(0.90, result.confidence))

        # Rule 2: BEAR regime + no relative strength -> max HOLD
        if regime and regime.regime == "BEAR":
            if result.signal.value in ("STRONG_BUY", "BUY"):
                # Check if stock has relative strength (price above 50-SMA)
                has_rs = (bundle.technicals.sma_50 and
                         bundle.technicals.current_price > bundle.technicals.sma_50)
                if not has_rs:
                    logger.info(f"  Calibration override: {result.signal.value} -> HOLD (BEAR regime, no relative strength)")
                    result.signal = Signal.HOLD
                    result.confidence = min(result.confidence, 0.50)

        # Rule 3: Quant score < 30 -> max SELL
        if quant and quant.overall_score < 30:
            if result.signal.value in ("STRONG_BUY", "BUY"):
                logger.info(f"  Calibration override: {result.signal.value} -> HOLD (quant score {quant.overall_score:.0f} < 30)")
                result.signal = Signal.HOLD
                result.confidence = min(result.confidence, 0.40)

        # Rule 4: HIGH risk + agents disagree -> max HOLD
        if risk.risk_level == "HIGH":
            signals = [technical.signal.value, fundamental.signal.value, sentiment.signal.value]
            bullish = sum(1 for s in signals if s in ("BUY", "STRONG_BUY"))
            bearish = sum(1 for s in signals if s in ("SELL", "STRONG_SELL"))
            if bullish > 0 and bearish > 0:  # disagreement
                if result.signal.value in ("STRONG_BUY", "BUY"):
                    logger.info(f"  Calibration override: {result.signal.value} -> HOLD (HIGH risk + agent disagreement)")
                    result.signal = Signal.HOLD
                    result.confidence = min(result.confidence, 0.45)

        # Rule 5: Earnings within 7 days -> reduce confidence
        if bundle.earnings and bundle.earnings.is_warning:
            result.confidence = min(result.confidence, result.confidence * 0.90)

        # Rule 6: STRONG signals require high confidence
        if result.signal.value in ("STRONG_BUY", "STRONG_SELL") and result.confidence < 0.55:
            # Downgrade to BUY/SELL
            if result.signal == Signal.STRONG_BUY:
                result.signal = Signal.BUY
            elif result.signal == Signal.STRONG_SELL:
                result.signal = Signal.SELL
            logger.info(f"  Calibration: downgraded STRONG signal to {result.signal.value} (confidence {result.confidence:.0%} < 55%)")

        # Rule 7: Price target coherence — if the LLM only filled low/high, derive the
        # midpoint; if it only filled price_target, keep existing behaviour (low/high stay None).
        if result.price_target is None and result.price_target_low and result.price_target_high:
            result.price_target = round((result.price_target_low + result.price_target_high) / 2.0, 2)
        # If only price_target given, leave low/high None (legacy path).
        # If all three given and midpoint drifts too far from point target, trust LLM's point.

        # Rule 8: Position-state-aware default action_advice when LLM omits it.
        # Pure defaulting — don't override an LLM-chosen action.
        if result.action_advice is None:
            pc = getattr(bundle, "_position_context", None)
            state = getattr(pc, "state", None) if pc else None
            if state is None or state == "NEW_ENTRY":
                mapping = {
                    "STRONG_BUY": "NEW_BUY", "BUY": "NEW_BUY",
                    "HOLD": "WAIT", "SELL": "WAIT", "STRONG_SELL": "WAIT",
                }
            else:
                mapping = {
                    "STRONG_BUY": "ADD", "BUY": "ADD",
                    "HOLD": "HOLD",
                    "SELL": "TRIM", "STRONG_SELL": "EXIT",
                }
            result.action_advice = mapping.get(result.signal.value, "HOLD")

        # Rule 9: If conflict_with_quant flagged but reason missing, leave it (logged downstream).
        if result.conflict_with_quant and not result.conflict_reason:
            logger.warning(f"  {bundle.symbol}: conflict_with_quant=True but conflict_reason empty")

        # Rule 10 (retail-UX): divergence_note is the user-facing plain-language
        # twin of conflict_reason. When the LLM flags divergence it MUST also
        # populate divergence_note; otherwise the Feishu card falls back to
        # a terse templated warning (rendered in feishu_card.py).
        if result.conflict_with_quant and not result.divergence_note:
            logger.warning(
                f"  {bundle.symbol}: conflict_with_quant=True but divergence_note empty — "
                "Feishu card will show templated fallback"
            )

        return result

    def _build_context(
        self,
        bundle: StockAnalysisBundle,
        technical: AgentAnalysis,
        fundamental: AgentAnalysis,
        sentiment: AgentAnalysis,
        risk: RiskAssessment,
        debate: Optional[DebateResult],
        sector: Optional[SectorComparison],
        memory_context: str = "",
        philosophy: Optional[PhilosophyDebateResult] = None,
    ) -> str:
        # Use the base agent's static helper to stay consistent across all prompts.
        from .base import BaseAgent

        lines = [
            BaseAgent.format_context_anchors(bundle),
        ]

        # Daily Macro Briefing (RAG layer) — routed only to Strategist + Risk.
        # Injected immediately after CONTEXT ANCHORS so systemic-risk verdict
        # is the SECOND thing the model reads, ahead of any stock-specific data.
        briefing = getattr(bundle, "_macro_briefing", "") or ""
        if briefing:
            lines.extend([
                "=== DAILY MACRO BRIEFING (RAG) — EVALUATE IN STEP 0.5 ===",
                briefing.rstrip(),
                "",
            ])

        lines.extend([
            f"=== Stock: {bundle.symbol} ({bundle.company_name}) ===",
            f"Current Price: ${bundle.price.current_price}  |  Change: {bundle.price.change_pct:+.2f}%",
        ])
        if bundle.fundamentals.analyst_target_mean:
            analyst_upside = (bundle.fundamentals.analyst_target_mean - bundle.price.current_price) / bundle.price.current_price * 100
            lines.append(f"Analyst Target: ${bundle.fundamentals.analyst_target_mean} ({analyst_upside:+.1f}% upside)")

        # Key fundamental data for price target calculation
        f = bundle.fundamentals
        if f.forward_pe or f.forward_eps:
            lines.append(f"Forward P/E: {f.forward_pe}  |  Forward EPS: {f.forward_eps}  |  Trailing EPS: {f.trailing_eps}")

        # Quantitative scores
        if hasattr(bundle, '_quant_scores') and bundle._quant_scores:
            qs = bundle._quant_scores
            lines.extend([
                "",
                "--- QUANTITATIVE SCORES (0-100, objective pre-analysis) ---",
                f"Overall Score: {qs.overall_score:.0f}/100",
                f"Technical Composite: {qs.technical_composite:.0f} "
                f"(Trend:{qs.trend_score:.0f} Momentum:{qs.momentum_score:.0f} "
                f"Volatility:{qs.volatility_score:.0f} Volume:{qs.volume_score:.0f})",
                f"Fundamental Composite: {qs.fundamental_composite:.0f} "
                f"(Valuation:{qs.valuation_score:.0f} Growth:{qs.growth_score:.0f} "
                f"Quality:{qs.quality_score:.0f} Analyst:{qs.analyst_score:.0f})",
            ])

        # Market regime
        if hasattr(bundle, '_market_regime') and bundle._market_regime:
            r = bundle._market_regime
            lines.extend([
                "",
                f"--- MARKET REGIME: {r.regime} (Score: {r.regime_score:+.0f}/100) ---",
                f"SPY: {r.spy_trend} | VIX: {r.vix_value} ({r.vix_level})",
                f"SPY vs MAs: {'Above' if r.spy_above_200sma else 'Below'} 200-SMA, "
                f"{'Above' if r.spy_above_50sma else 'Below'} 50-SMA | "
                f"50/200: {'Golden' if r.spy_50_above_200 else 'Death'} cross",
            ])
            if r.spy_change_1m is not None:
                lines.append(f"SPY Returns: 1M {r.spy_change_1m:+.1f}%, 3M {r.spy_change_3m:+.1f}%")
            if r.yield_curve_note:
                lines.append(f"Yield Curve: {r.yield_curve_note}")

        # Earnings warning
        if bundle.earnings and bundle.earnings.days_until_earnings is not None:
            lines.append(f"\n⚠️ Earnings in {bundle.earnings.days_until_earnings} days"
                        + (" — IMMINENT, reduce confidence" if bundle.earnings.is_warning else ""))

        lines.extend([
            "",
            "--- TECHNICAL ANALYST ---",
            f"Signal: {technical.signal.value}  |  Confidence: {technical.confidence:.0%}",
            f"Reasoning: {technical.reasoning}",
            f"Key Factors: {', '.join(technical.key_factors)}",
            "",
            "--- FUNDAMENTAL ANALYST ---",
            f"Signal: {fundamental.signal.value}  |  Confidence: {fundamental.confidence:.0%}",
            f"Reasoning: {fundamental.reasoning}",
            f"Key Factors: {', '.join(fundamental.key_factors)}",
            "",
            "--- SENTIMENT ANALYST ---",
            f"Signal: {sentiment.signal.value}  |  Confidence: {sentiment.confidence:.0%}",
            f"Reasoning: {sentiment.reasoning}",
            f"Key Factors: {', '.join(sentiment.key_factors)}",
            "",
            "--- RISK MANAGER ---",
            f"Risk Level: {risk.risk_level}  |  Max Position: {risk.max_position_pct}%",
            f"Stop-Loss: {risk.stop_loss_pct}%  |  Risk/Reward: {risk.risk_reward_ratio}",
            f"Key Risks: {', '.join(risk.key_risks)}",
            f"Reasoning: {risk.reasoning}",
        ])

        # V4: Enrichment data summaries
        if bundle.financial_statements:
            fs = bundle.financial_statements
            enrichment_lines = []
            if fs.balance_sheet:
                bs = fs.balance_sheet
                parts = []
                if bs.current_ratio is not None:
                    parts.append(f"Current Ratio: {bs.current_ratio:.2f}")
                if bs.quick_ratio is not None:
                    parts.append(f"Quick Ratio: {bs.quick_ratio:.2f}")
                if bs.total_debt is not None:
                    debt_label = f"${bs.total_debt / 1e9:.1f}B" if abs(bs.total_debt) >= 1e9 else f"${bs.total_debt / 1e6:.0f}M"
                    parts.append(f"Total Debt: {debt_label}")
                if parts:
                    enrichment_lines.append("Balance Sheet: " + " | ".join(parts))
            if fs.cash_flow:
                cf = fs.cash_flow
                parts = []
                if cf.fcf_trend:
                    parts.append(f"FCF Trend: {cf.fcf_trend}")
                if cf.ocf_to_net_income is not None:
                    parts.append(f"OCF/NI: {cf.ocf_to_net_income:.2f}")
                if parts:
                    enrichment_lines.append("Cash Flow: " + " | ".join(parts))
            if enrichment_lines:
                lines.extend(["", "--- FINANCIAL HEALTH (V4) ---"] + enrichment_lines)

        if bundle.options and bundle.options.formatted_summary:
            lines.extend([
                "",
                "--- OPTIONS SENTIMENT (V4) ---",
                bundle.options.formatted_summary,
            ])

        if bundle.analyst_intel and bundle.analyst_intel.formatted_summary:
            lines.extend([
                "",
                "--- ANALYST INTELLIGENCE (V4) ---",
                bundle.analyst_intel.formatted_summary,
            ])

        if bundle.ml_score and bundle.ml_score.features_computed:
            ml = bundle.ml_score
            direction_emoji = {"UP": "▲", "DOWN": "▼", "NEUTRAL": "◆"}.get(ml.predicted_direction, "◆")
            ml_lines = [
                f"ML Score: {ml.ml_score:.1f}/100  Direction: {direction_emoji} {ml.predicted_direction}  "
                f"P(Up): {ml.probability_up:.1%}",
            ]
            if not ml.model_available:
                ml_lines.append("(Model not trained — run scripts/train_ml_model.py to enable)")
            lines.extend([
                "",
                "--- ML PREDICTION SCORE (Tier 4) ---",
            ] + ml_lines)

        if debate:
            convergence = classify_debate_convergence(
                debate.bull_confidence_shift, debate.bear_confidence_shift
            )
            lines.extend([
                "",
                "--- BULL/BEAR DEBATE VERDICT ---",
                f"Verdict: {debate.verdict} (Confidence: {debate.verdict_confidence:.0%})",
                f"Bull Case: {debate.bull_case.reasoning}",
                f"  Arguments: {', '.join(debate.bull_case.arguments)}",
                f"Bear Case: {debate.bear_case.reasoning}",
                f"  Arguments: {', '.join(debate.bear_case.arguments)}",
                f"Judge: {debate.verdict_reasoning}",
                f"Key Contentions: {', '.join(debate.key_contention_points)}",
                # Trajectory signal — round 3 added the shifts; round 4 surfaces
                # them so Step 2.5 in system.md can override the raw verdict
                # when the trajectory contradicts it.
                f"Bull Confidence Shift: {debate.bull_confidence_shift:+.2f}  "
                f"({_shift_label(debate.bull_confidence_shift)})",
                f"Bear Confidence Shift: {debate.bear_confidence_shift:+.2f}  "
                f"({_shift_label(debate.bear_confidence_shift)})",
                f"Convergence Signal: {convergence}",
            ])

        if sector:
            lines.extend([
                "",
                f"--- SECTOR COMPARISON ({sector.sector}) ---",
                f"Valuation: {sector.relative_valuation} | Momentum: {sector.relative_momentum}",
                f"Peers: {', '.join(sector.peers)}",
                f"Key Differences: {', '.join(sector.key_differences)}",
                f"Assessment: {sector.reasoning}",
            ])

        if philosophy:
            lines.extend([
                "",
                f"--- NAMED INVESTOR PHILOSOPHIES ({len(philosophy.analyses)} perspectives) ---",
            ])
            if philosophy.consensus_signal:
                lines.append(f"Consensus: {philosophy.consensus_signal}")
            else:
                lines.append("No consensus — significant disagreement among philosophies")

            for a in philosophy.analyses:
                buy_at = f" | Would buy at: ${a.would_buy_at:.0f}" if a.would_buy_at else ""
                lines.extend([
                    f"\n  {a.philosopher}: {a.signal.value} ({a.confidence:.0%}){buy_at}",
                    f"  Thesis: {a.investment_thesis}",
                    f"  Key: {', '.join(a.key_factors[:3])}",
                ])

            if philosophy.key_disagreements:
                lines.append("\n  Key Disagreements:")
                for d in philosophy.key_disagreements[:3]:
                    lines.append(f"    • {d}")

        if memory_context:
            lines.append(memory_context)

        return "\n".join(lines)
