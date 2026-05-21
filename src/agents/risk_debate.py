"""Three-way Risk Debate system inspired by TradingAgents framework.

Aggressive, Conservative, and Neutral risk analysts debate in round-robin,
then a Portfolio Manager judge resolves the debate into a final risk assessment.
"""

import logging

from ..data.models import (
    AgentAnalysis,
    RiskAssessment,
    RiskDebateArgument,
    RiskDebateResult,
    StockAnalysisBundle,
)
from ..llm.provider import LLMProvider
from .base import get_role_loader

logger = logging.getLogger(__name__)

AGGRESSIVE_SYSTEM = """You are an Aggressive Risk Analyst at a hedge fund. You champion high-risk/high-reward opportunities.

Your job is to argue for LARGER position sizes, tighter stop-losses (to manage risk while maximizing exposure), and higher risk tolerance. You believe that missing a big opportunity is worse than taking a controlled loss.

Challenge conservative views — show where caution leads to missed gains. Use data to justify that risk/reward is favorable.

{round_context}

Respond with: arguments (3-5 points favoring aggressive positioning), confidence (0.0-1.0), reasoning (2-3 sentences)."""

CONSERVATIVE_SYSTEM = """You are a Conservative Risk Analyst at a hedge fund. You prioritize capital preservation above all else.

Your job is to argue for SMALLER position sizes, wider stop-losses, and lower risk tolerance. You believe that avoiding drawdowns compounds better than chasing upside. A 50% loss requires a 100% gain to recover.

Challenge aggressive views — show where overconfidence leads to catastrophic losses. Use data to justify caution.

{round_context}

Respond with: arguments (3-5 points favoring conservative positioning), confidence (0.0-1.0), reasoning (2-3 sentences)."""

NEUTRAL_SYSTEM = """You are a Neutral Risk Analyst at a hedge fund. You balance both aggressive and conservative perspectives.

Your job is to find the optimal middle ground. Acknowledge valid points from both sides. Propose position sizing and risk parameters that balance opportunity capture with downside protection.

Consider: current volatility regime, the stock's specific risk profile, and portfolio-level diversification.

{round_context}

Respond with: arguments (3-5 balanced points), confidence (0.0-1.0), reasoning (2-3 sentences)."""

PORTFOLIO_MANAGER_SYSTEM = """You are the Portfolio Manager — the final judge of the risk debate. You have heard arguments from three risk analysts:
- Aggressive: favors larger positions and higher risk tolerance
- Conservative: favors smaller positions and capital preservation
- Neutral: seeks a balanced approach

Review all arguments across all rounds. Determine the appropriate risk parameters.

Consider: quality of evidence, current market regime, the stock's specific risk profile, and the weight of majority opinion.

Respond with:
- final_risk_level: "LOW", "MEDIUM", or "HIGH"
- max_position_pct: 1-10 (max portfolio allocation %)
- stop_loss_pct: suggested stop-loss %
- risk_reward_ratio: estimated ratio
- key_risks: 3-5 specific risk factors
- reasoning: 2-3 sentences explaining your decision"""


class RiskDebateManager:

    def __init__(self, llm: LLMProvider, judge_llm: LLMProvider | None = None, rounds: int = 1):
        self.llm = llm
        self.judge_llm = judge_llm or llm
        self.rounds = rounds

    def _load_prompt(self, role_name: str, fallback: str) -> str:
        try:
            loader = get_role_loader()
            return loader.load_system_prompt(role_name)
        except FileNotFoundError:
            return fallback

    def run_debate(
        self,
        bundle: StockAnalysisBundle,
        technical: AgentAnalysis,
        fundamental: AgentAnalysis,
        sentiment: AgentAnalysis,
    ) -> RiskDebateResult:
        base_context = self._build_base_context(bundle, technical, fundamental, sentiment)

        aggressive_history: list[RiskDebateArgument] = []
        conservative_history: list[RiskDebateArgument] = []
        neutral_history: list[RiskDebateArgument] = []

        for round_num in range(1, self.rounds + 1):
            round_ctx = self._round_context(
                round_num, aggressive_history, conservative_history, neutral_history
            )

            # Aggressive argues
            agg_prompt = self._load_prompt("risk_aggressive", AGGRESSIVE_SYSTEM).replace("{{round_context}}", round_ctx)
            agg_arg = self.llm.analyze(agg_prompt, base_context, RiskDebateArgument)
            agg_arg.position = "aggressive"
            aggressive_history.append(agg_arg)

            # Conservative argues (sees aggressive's argument)
            con_extra = (
                f"\n\n--- Aggressive Analyst's Round {round_num} ---\n"
                f"{agg_arg.reasoning}\nPoints: {', '.join(agg_arg.arguments)}"
            )
            con_prompt = self._load_prompt("risk_conservative", CONSERVATIVE_SYSTEM).replace("{{round_context}}", round_ctx)
            con_arg = self.llm.analyze(con_prompt, base_context + con_extra, RiskDebateArgument)
            con_arg.position = "conservative"
            conservative_history.append(con_arg)

            # Neutral argues (sees both)
            neu_extra = (
                f"\n\n--- Aggressive Analyst's Round {round_num} ---\n"
                f"{agg_arg.reasoning}\nPoints: {', '.join(agg_arg.arguments)}"
                f"\n\n--- Conservative Analyst's Round {round_num} ---\n"
                f"{con_arg.reasoning}\nPoints: {', '.join(con_arg.arguments)}"
            )
            neu_prompt = self._load_prompt("risk_neutral", NEUTRAL_SYSTEM).replace("{{round_context}}", round_ctx)
            neu_arg = self.llm.analyze(neu_prompt, base_context + neu_extra, RiskDebateArgument)
            neu_arg.position = "neutral"
            neutral_history.append(neu_arg)

            logger.info(
                f"  risk debate round {round_num}: "
                f"aggressive({agg_arg.confidence:.0%}) vs "
                f"conservative({con_arg.confidence:.0%}) vs "
                f"neutral({neu_arg.confidence:.0%})"
            )

        # Portfolio Manager judges
        judge_context = self._build_judge_context(
            base_context, aggressive_history, conservative_history, neutral_history
        )
        verdict = self.judge_llm.analyze(
            self._load_prompt("portfolio_manager", PORTFOLIO_MANAGER_SYSTEM), judge_context, RiskDebateResult
        )
        verdict.aggressive_case = aggressive_history[-1]
        verdict.conservative_case = conservative_history[-1]
        verdict.neutral_case = neutral_history[-1]

        logger.info(
            f"  risk debate verdict: {verdict.final_risk_level} "
            f"(max position {verdict.max_position_pct}%)"
        )
        return verdict

    def _build_base_context(
        self,
        bundle: StockAnalysisBundle,
        technical: AgentAnalysis,
        fundamental: AgentAnalysis,
        sentiment: AgentAnalysis,
    ) -> str:
        p = bundle.price
        f = bundle.fundamentals
        lines = [
            f"Stock: {bundle.symbol} ({bundle.company_name}) @ ${p.current_price}",
            f"Change: {p.change_pct:+.2f}%  |  52W Range: ${p.low_52w} - ${p.high_52w}",
            f"Volume: {p.volume:,}  |  Avg Volume: {p.avg_volume:,}",
            f"Beta: {f.beta or 'N/A'}  |  Debt/Equity: {f.debt_to_equity or 'N/A'}",
            f"Free Cash Flow: {f.free_cashflow or 'N/A'}",
            "",
            f"Technical: {technical.signal.value} ({technical.confidence:.0%})",
            f"  {technical.reasoning}",
            f"Fundamental: {fundamental.signal.value} ({fundamental.confidence:.0%})",
            f"  {fundamental.reasoning}",
            f"Sentiment: {sentiment.signal.value} ({sentiment.confidence:.0%})",
            f"  {sentiment.reasoning}",
        ]
        if bundle.macro:
            m = bundle.macro
            lines.append(
                f"\nMacro: Fed={m.fed_funds_rate}%, CPI={m.cpi_yoy}%, "
                f"VIX={m.vix}, Unemployment={m.unemployment}%"
            )
        return "\n".join(lines)

    def _round_context(
        self,
        round_num: int,
        aggressive: list[RiskDebateArgument],
        conservative: list[RiskDebateArgument],
        neutral: list[RiskDebateArgument],
    ) -> str:
        if round_num == 1:
            return "This is the opening round. Present your initial risk assessment."
        parts = [f"This is round {round_num} of {self.rounds}. Prior arguments:"]
        if aggressive:
            parts.append(f"Aggressive: {aggressive[-1].reasoning}")
        if conservative:
            parts.append(f"Conservative: {conservative[-1].reasoning}")
        if neutral:
            parts.append(f"Neutral: {neutral[-1].reasoning}")
        return "\n".join(parts)

    def _build_judge_context(
        self,
        base_context: str,
        aggressive: list[RiskDebateArgument],
        conservative: list[RiskDebateArgument],
        neutral: list[RiskDebateArgument],
    ) -> str:
        lines = [base_context, "\n=== RISK DEBATE TRANSCRIPT ==="]
        for i in range(len(aggressive)):
            lines.extend([
                f"\n--- Round {i + 1} ---",
                f"AGGRESSIVE ({aggressive[i].confidence:.0%}): {aggressive[i].reasoning}",
                f"  Points: {', '.join(aggressive[i].arguments)}",
                f"CONSERVATIVE ({conservative[i].confidence:.0%}): {conservative[i].reasoning}",
                f"  Points: {', '.join(conservative[i].arguments)}",
                f"NEUTRAL ({neutral[i].confidence:.0%}): {neutral[i].reasoning}",
                f"  Points: {', '.join(neutral[i].arguments)}",
            ])
        return "\n".join(lines)
