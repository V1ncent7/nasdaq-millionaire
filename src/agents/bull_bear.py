"""Bull/Bear Debate system inspired by TradingAgents framework."""

import logging

from ..data.models import AgentAnalysis, DebateArgument, DebateResult, StockAnalysisBundle
from ..llm.provider import LLMProvider
from .base import get_role_loader

logger = logging.getLogger(__name__)

BULL_SYSTEM = """You are a Bull Researcher at a hedge fund. Your job is to construct the strongest possible BULLISH case for this stock.

Find every reason to be optimistic: growth catalysts, undervaluation, positive momentum, competitive advantages.
Challenge bearish arguments with counterevidence. Be persuasive but grounded in data.

{round_context}

Respond with: arguments (3-5 strong bull points), evidence (specific data points supporting each argument), confidence (0.0-1.0), reasoning (2-3 sentences)."""

BEAR_SYSTEM = """You are a Bear Researcher at a hedge fund. Your job is to construct the strongest possible BEARISH case for this stock.

Find every reason to be cautious: overvaluation, slowing growth, technical weakness, macro headwinds, competitive threats.
Challenge bullish arguments with counterevidence. Be persuasive but grounded in data.

{round_context}

Respond with: arguments (3-5 strong bear points), evidence (specific data points supporting each argument), confidence (0.0-1.0), reasoning (2-3 sentences)."""

JUDGE_SYSTEM = """You are an impartial Debate Judge evaluating bull vs bear arguments for a stock investment.

Review both sides' arguments across all debate rounds. Determine which side made the stronger case.
Consider: quality of evidence, logical coherence, acknowledgment of counterarguments, and risk/reward asymmetry.

Respond with:
- verdict: "bull_wins", "bear_wins", or "balanced"
- verdict_reasoning: 2-3 sentences explaining your judgment
- verdict_confidence: 0.0-1.0
- key_contention_points: 3-5 unresolved disagreements between bull and bear"""


class DebateManager:

    def __init__(self, llm: LLMProvider, rounds: int = 3):
        self.llm = llm
        self.rounds = rounds

    def _load_prompt(self, role_name: str) -> str:
        """Load system prompt from role files, fallback to inline."""
        try:
            loader = get_role_loader()
            return loader.load_system_prompt(role_name)
        except FileNotFoundError:
            return {"bull_researcher": BULL_SYSTEM, "bear_researcher": BEAR_SYSTEM, "debate_judge": JUDGE_SYSTEM}[role_name]

    def run_debate(
        self,
        bundle: StockAnalysisBundle,
        technical: AgentAnalysis,
        fundamental: AgentAnalysis,
        sentiment: AgentAnalysis,
    ) -> DebateResult:
        base_context = self._build_base_context(bundle, technical, fundamental, sentiment)

        bull_history: list[DebateArgument] = []
        bear_history: list[DebateArgument] = []

        for round_num in range(1, self.rounds + 1):
            round_ctx = self._round_context(round_num, bull_history, bear_history)

            # Bull argues
            bull_prompt = self._load_prompt("bull_researcher").replace("{{round_context}}", round_ctx)
            bull_arg = self.llm.analyze(bull_prompt, base_context, DebateArgument)
            bull_arg.position = "bull"
            bull_history.append(bull_arg)

            # Bear argues (sees bull's latest argument)
            bear_extra = (
                f"\n\n--- Bull's Round {round_num} Argument ---\n"
                f"{bull_arg.reasoning}\nPoints: {', '.join(bull_arg.arguments)}"
            )
            bear_prompt = self._load_prompt("bear_researcher").replace("{{round_context}}", round_ctx)
            bear_arg = self.llm.analyze(bear_prompt, base_context + bear_extra, DebateArgument)
            bear_arg.position = "bear"
            bear_history.append(bear_arg)

            logger.info(
                f"  debate round {round_num}: "
                f"bull({bull_arg.confidence:.0%}) vs bear({bear_arg.confidence:.0%})"
            )

        # Judge evaluates
        judge_context = self._build_judge_context(base_context, bull_history, bear_history)
        verdict = self.llm.analyze(self._load_prompt("debate_judge"), judge_context, DebateResult)
        verdict.bull_case = bull_history[-1]
        verdict.bear_case = bear_history[-1]

        # Convergence signal: did either side concede ground over the debate?
        verdict.bull_confidence_shift = self._compute_confidence_shift(bull_history)
        verdict.bear_confidence_shift = self._compute_confidence_shift(bear_history)

        logger.info(
            "  debate verdict: %s (%.0f%%)  bull_shift=%+.2f  bear_shift=%+.2f",
            verdict.verdict,
            verdict.verdict_confidence * 100,
            verdict.bull_confidence_shift,
            verdict.bear_confidence_shift,
        )
        return verdict

    def _build_base_context(
        self, bundle: StockAnalysisBundle, technical: AgentAnalysis,
        fundamental: AgentAnalysis, sentiment: AgentAnalysis,
    ) -> str:
        lines = [
            f"Stock: {bundle.symbol} ({bundle.company_name}) @ ${bundle.price.current_price}",
            f"52W Range: ${bundle.price.low_52w} - ${bundle.price.high_52w}",
            f"\nTechnical: {technical.signal.value} ({technical.confidence:.0%}) - {technical.reasoning}",
            f"Key factors: {', '.join(technical.key_factors)}",
            f"\nFundamental: {fundamental.signal.value} ({fundamental.confidence:.0%}) - {fundamental.reasoning}",
            f"Key factors: {', '.join(fundamental.key_factors)}",
            f"\nSentiment: {sentiment.signal.value} ({sentiment.confidence:.0%}) - {sentiment.reasoning}",
            f"Key factors: {', '.join(sentiment.key_factors)}",
        ]
        if bundle.macro:
            m = bundle.macro
            lines.append(
                f"\nMacro: Fed={m.fed_funds_rate}%, CPI={m.cpi_yoy}%, "
                f"VIX={m.vix}, 10Y={m.ten_year_yield}%"
            )
        return "\n".join(lines)

    def _round_context(self, round_num: int, bull_history: list, bear_history: list) -> str:
        """Build the round-N round_context block.

        R1: opening brief, no rebuttal demand.
        R2+: enumerate opponent's most-recent points and require the response
        to fill `addressed_opponent_point` + `addressed_action` (rebut|concede).
        Token-efficient — only the OPPONENT'S MOST RECENT round is cited.
        """
        if round_num == 1:
            return "This is the opening round. Present your initial case."

        # Whichever side is now arguing, the OPPONENT is the side whose
        # history has at least one entry already. By construction in
        # `run_debate`, bull always argues first, so when this method is
        # called for bull-R2, bear_history has 1 entry; when called for
        # bear-R2, bull_history has 2 entries while bear_history has 1.
        # In both cases the OPPONENT's latest round is at index `round_num-2`
        # for bull (i.e. bear's R(round_num-1)) — but we keep it simple and
        # use whichever side has a strictly longer history.
        opponent_history = (
            bear_history if len(bear_history) >= len(bull_history) else bull_history
        )
        if not opponent_history:
            return f"This is round {round_num} of {self.rounds}. Present your case."

        opponent_last = opponent_history[-1]
        side_label = (opponent_last.position or "opponent").upper()
        numbered_points = "\n".join(
            f"  {i}. {pt}" for i, pt in enumerate(opponent_last.arguments[:5], 1)
        )

        return (
            f"This is round {round_num} of {self.rounds} — REBUTTAL ROUND.\n\n"
            f"Opponent ({side_label}) just argued at "
            f"{opponent_last.confidence:.0%} confidence. Their key points:\n"
            f"{numbered_points}\n\n"
            f"Their reasoning: {opponent_last.reasoning}\n\n"
            "REBUTTAL CONTRACT — you MUST do all three:\n"
            "  1. Pick exactly ONE of their points above and put it (verbatim "
            "or paraphrased) in `addressed_opponent_point`.\n"
            "  2. Set `addressed_action` to either 'rebut' (you can counter it "
            "with new evidence) or 'concede' (you cannot — acknowledge it).\n"
            "  3. If you concede, LOWER your own confidence by ≥0.05 vs your "
            "previous round. If you rebut, you may keep or raise confidence "
            "but MUST cite the new evidence in `evidence[]`.\n"
            "Do not restate your prior case verbatim — engage the cited point."
        )

    @staticmethod
    def _compute_confidence_shift(history: list[DebateArgument]) -> float:
        """Last-round confidence minus first-round. 0.0 if <2 rounds.

        Negative = side conceded ground over the debate.
        Positive = side strengthened.
        Small absolute on both sides = balanced; large on one side = that
        side dominated.
        """
        if len(history) < 2:
            return 0.0
        return history[-1].confidence - history[0].confidence

    def _build_judge_context(
        self, base_context: str, bull_history: list[DebateArgument],
        bear_history: list[DebateArgument],
    ) -> str:
        lines = [base_context, "\n=== DEBATE TRANSCRIPT ==="]
        for i, (bull, bear) in enumerate(zip(bull_history, bear_history), 1):
            lines.extend([
                f"\n--- Round {i} ---",
                f"BULL ({bull.confidence:.0%}): {bull.reasoning}",
                f"  Points: {', '.join(bull.arguments)}",
            ])
            if bull.addressed_opponent_point:
                lines.append(
                    f"  ↳ {bull.addressed_action or '(unspecified)'}: "
                    f"{bull.addressed_opponent_point}"
                )
            lines.extend([
                f"BEAR ({bear.confidence:.0%}): {bear.reasoning}",
                f"  Points: {', '.join(bear.arguments)}",
            ])
            if bear.addressed_opponent_point:
                lines.append(
                    f"  ↳ {bear.addressed_action or '(unspecified)'}: "
                    f"{bear.addressed_opponent_point}"
                )

        # Confidence trajectory — surfaces convergence/domination so the
        # judge cannot ignore the shift signal.
        if bull_history and bear_history:
            bull_shift = self._compute_confidence_shift(bull_history)
            bear_shift = self._compute_confidence_shift(bear_history)
            bull_path = " → ".join(f"{a.confidence:.0%}" for a in bull_history)
            bear_path = " → ".join(f"{a.confidence:.0%}" for a in bear_history)
            lines.extend([
                "\n=== Confidence Trajectory (signal of who conceded) ===",
                f"BULL: {bull_path}  (shift {bull_shift:+.2f})",
                f"BEAR: {bear_path}  (shift {bear_shift:+.2f})",
                "Negative shift = that side conceded ground; large opposite "
                "shifts = a clear dominator emerged; small shifts on both = "
                "balanced.",
            ])
        return "\n".join(lines)
