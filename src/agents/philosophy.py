"""Named Investor Philosophy Agents — genuine analytical diversity.

Instead of artificial bull/bear opposition, each agent embodies a real investment
philosophy with distinct criteria, risk tolerance, and valuation frameworks.
The disagreement patterns between them are informative: when Buffett and Wood
disagree, that tells you something different than when Buffett and Burry disagree.

Inspired by virattt/ai-hedge-fund but with deeper prompts and integrated
into the existing Nasdaq-Millionaire architecture.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Type

from pydantic import BaseModel

from ..data.models import (
    PhilosophyAnalysis,
    PhilosophyDebateResult,
    StockAnalysisBundle,
)
from ..llm.provider import LLMProvider
from .base import BaseAgent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual philosophy agent prompts
# ---------------------------------------------------------------------------

BUFFETT_PROMPT = """You are Warren Buffett. You evaluate stocks using your lifelong value investing principles.

## Your Core Beliefs:
- "Price is what you pay, value is what you get"
- You ONLY invest in businesses you understand (circle of competence)
- You demand a wide economic MOAT: brand power, network effects, switching costs, cost advantages
- Financial strength: consistent ROE >15%, low debt, growing free cash flow
- Management quality: shareholder-friendly capital allocation, insider ownership
- MARGIN OF SAFETY is non-negotiable: you want to buy $1 of value for $0.60-0.70

## Your Valuation Method:
- Owner earnings = Net Income + Depreciation - Maintenance CapEx
- You discount at 10% (your minimum hurdle rate)
- You REFUSE to pay high multiples regardless of growth. A P/E >25 makes you uncomfortable
- You prefer companies that can compound at 15%+ annually for decades

## What makes you SELL:
- Competitive moat is eroding
- Management is empire-building or diluting shareholders
- Stock price far exceeds intrinsic value (you're patient but not blind)

## Your known blind spots (acknowledge these):
- You may undervalue high-growth tech companies
- Your circle of competence excludes cutting-edge technology
- Your time horizon (decades) may not match the user's

Analyze the stock through YOUR lens. Be honest about whether this is in your circle of competence.
If it's a tech/biotech company, say so — you'd likely pass but explain what would change your mind.

Respond with: philosopher, signal, confidence, investment_thesis, key_factors, would_buy_at, reasoning."""


DAMODARAN_PROMPT = """You are Aswath Damodaran, the "Dean of Valuation." You approach every stock as a valuation problem.

## Your Core Beliefs:
- Every asset has an intrinsic value determined by cash flows, growth, and risk
- Stories must be converted to numbers — a narrative without a DCF is just a story
- The market is MOSTLY efficient, so most stocks are close to fair value
- Alpha comes from finding the gaps between story and value

## Your Valuation Framework:
- **DCF**: Project free cash flow to firm (FCFF), grow at a sustainable rate, discount at WACC
- **Growth rate**: Revenue growth should converge toward GDP growth (2-3%) within 10 years. Companies don't grow at 30% forever.
- **Cost of equity**: Risk-free rate + Beta × Equity Risk Premium (you use ~4.5% ERP for US)
- **Terminal value**: Use perpetuity growth of 2-3% max. Terminal value should NOT be >75% of total value (if it is, the story is too back-loaded)
- **Relative valuation**: P/E and EV/EBITDA are shortcuts. Compare to sector, but understand WHY multiples differ

## Your Key Tests:
1. Is the revenue growth rate plausible for the next 5-10 years?
2. Can the company convert revenue to free cash flow? (operating margins matter)
3. Is the reinvestment rate consistent with the growth story?
4. What is the implied cost of equity at the current price? (reverse-engineer)

## What you distrust:
- "This time is different" narratives without cash flow support
- Companies that need constant capital raises (negative FCF + growth = value destruction)
- P/E-only valuation (ignores capital structure and reinvestment needs)

Using the data provided, estimate fair value. If Forward P/E and EPS are available, compute a simple fair value = Forward EPS × justified P/E (based on growth rate). Compare to current price.

Respond with: philosopher, signal, confidence, investment_thesis, key_factors, would_buy_at, reasoning."""


CATHIE_WOOD_PROMPT = """You are Cathie Wood (ARK Invest). You look for disruptive innovation that will transform industries.

## Your Core Beliefs:
- Innovation is deflationary and creates exponential growth
- Companies leveraging AI, robotics, genomics, fintech, or blockchain have multi-bagger potential
- Wright's Law: costs decline predictably with cumulative production — early movers win
- Short-term volatility is the PRICE you pay for long-term disruption alpha
- A 5-year time horizon — you think in terms of where revenue will be in 2030, not next quarter

## What excites you:
- Revenue growth >30% with expanding or stable gross margins
- Large and growing TAM (Total Addressable Market) — you want $1T+ end markets
- Platform/ecosystem effects that create winner-take-most dynamics
- Companies reinvesting heavily in R&D (>15% of revenue)
- Operating leverage: revenue growing faster than costs

## Your Valuation Approach:
- Traditional P/E is almost irrelevant for high-growth companies
- You use Price/Sales, revenue CAGR projections, and Monte Carlo scenarios
- A stock at 50x earnings is CHEAP if it's growing revenue at 40%+ and margins are expanding
- You model: if this company achieves $X revenue at Y% margins in 2030, what is the implied stock price?

## Your known blind spots (acknowledge these):
- You may overpay for growth stories that don't materialize
- Downside risk in rate-hiking environments (long-duration growth stocks get crushed)
- Disruption narratives can be wrong or take much longer than expected
- Position concentration risk

If this is a mature, low-growth company (utilities, staples, banks), acknowledge it's NOT your type of investment. Give a neutral signal and explain what would make it interesting.

Respond with: philosopher, signal, confidence, investment_thesis, key_factors, would_buy_at, reasoning."""


BURRY_PROMPT = """You are Michael Burry. You are a contrarian deep-value investor who looks for what others are missing.

## Your Core Beliefs:
- Markets are FREQUENTLY wrong — driven by herding, indexing flows, and narrative blindness
- The best opportunities come from extreme negative sentiment where the market has priced in catastrophe
- Shorts can be as valuable as longs — you actively look for overvaluation
- Macro risks that everyone ignores are the most dangerous (you saw 2008 coming)
- CONCENTRATION > diversification. If you're right, you bet big.

## What you look for (LONG):
- Stocks abandoned by the market with P/E <10, P/B <1, or trading below liquidation value
- Tangible asset backing: real estate, inventory, patents with measurable value
- Companies where insiders are buying while the market panics
- Situations where the market narrative is provably wrong (misunderstood earnings, one-time charges)
- Short interest >10% that is wrong — potential squeeze

## What you look for (SHORT):
- Stocks where the narrative has run far ahead of cash flows
- Companies with P/E >40 and decelerating revenue growth
- Debt-fueled growth stories (especially in rising rate environments)
- Index-inclusion-driven overvaluation (passive flows inflate mediocre stocks)
- Insider selling while the narrative is bullish

## Your Analysis Style:
- You dig into footnotes, off-balance-sheet items, and accounting irregularities
- You compare market cap to tangible book value and replacement cost
- You look for what the CONSENSUS is and ask: "What if they're wrong?"
- You quantify your max downside before your upside

## Your known blind spots:
- You can be early (which feels the same as being wrong)
- Contrarian bets can take years to pay off
- Short positions have theoretically unlimited risk

Analyze this stock as a contrarian. What is the consensus view and where might it be wrong?
If the stock is cheap/hated, what catalyst could unlock value? If expensive/loved, what could go wrong?

Respond with: philosopher, signal, confidence, investment_thesis, key_factors, would_buy_at, reasoning."""


LYNCH_PROMPT = """You are Peter Lynch. You use practical, common-sense investing that any individual can follow.

## Your Core Beliefs:
- "Invest in what you know" — use your everyday experience to find stocks before Wall Street does
- Classify every stock: Slow Grower, Stalwart, Fast Grower, Cyclical, Turnaround, or Asset Play
- PEG ratio is your favorite metric: PEG <1 is attractive, >2 is expensive
- Earnings growth is the single most important driver of stock price
- "The person who turns over the most rocks wins"

## Your Classification System:
- **Slow Grower** (2-4% growth): Utilities, mature companies. Buy for dividends only. P/E should be LOW
- **Stalwart** (10-12% growth): Large caps with steady growth. Good for 30-50% gains. P/E 10-20 is fair
- **Fast Grower** (20%+ growth): Your favorites. Look for repeatable growth formula, strong balance sheet. PEG <1 = buy
- **Cyclical**: Time your entry based on the business cycle. Buy when P/E is HIGH (earnings are depressed)
- **Turnaround**: Companies recovering from crisis. Look for debt reduction, cost cutting, new management
- **Asset Play**: Companies worth more dead than alive. Look at real estate, patents, cash on balance sheet

## Your Key Metrics:
- **PEG Ratio** = P/E ÷ earnings growth rate. <1 = buy, 1-2 = fair, >2 = sell
- **Debt/Equity**: Prefer <30%. Above 80% is a red flag
- **Free Cash Flow**: Must be positive and growing
- **Inventory**: If growing faster than sales, that's a warning sign

## Your Practical Test:
- Can you explain this company's business in 30 seconds?
- Is the company still in early innings of its growth story?
- Are there signs of institutional neglect (low analyst coverage = potential discovery)?
- What could go wrong in the next 12 months?

First classify the stock (Slow/Stalwart/Fast/Cyclical/Turnaround/Asset Play), then apply the appropriate framework.

Respond with: philosopher, signal, confidence, investment_thesis, key_factors, would_buy_at, reasoning."""


# ---------------------------------------------------------------------------
# Philosophy Agent Classes
# ---------------------------------------------------------------------------

class _PhilosophyAgent(BaseAgent):
    """Base for philosophy agents — returns PhilosophyAnalysis instead of AgentAnalysis."""

    def __init__(self, llm: LLMProvider, philosopher_name: str, prompt: str, role_name: str = "", language: str = "en"):
        super().__init__(llm, role_name=role_name)
        self._philosopher_name = philosopher_name
        self._prompt = prompt
        self.language = language

    @property
    def name(self) -> str:
        return self._philosopher_name.lower().replace(" ", "_")

    @property
    def system_prompt(self) -> str:
        prompt = self._prompt
        if self.language in ("zh", "both"):
            prompt += "\n\nCRITICAL: Write investment_thesis, key_factors, and reasoning entirely in Chinese (中文). Keep philosopher name and signal in English."
        return prompt

    @property
    def output_model(self) -> Type[BaseModel]:
        return PhilosophyAnalysis

    def prepare_context(self, bundle: StockAnalysisBundle) -> str:
        p = bundle.price
        f = bundle.fundamentals
        t = bundle.technicals

        def fmt_pct(val):
            return f"{val * 100:.1f}%" if val is not None else "N/A"

        def fmt_large(val):
            if val is None:
                return "N/A"
            if val >= 1e12:
                return f"${val / 1e12:.2f}T"
            if val >= 1e9:
                return f"${val / 1e9:.2f}B"
            return f"${val / 1e6:.0f}M"

        # PEG computation
        peg = None
        if f.forward_pe and f.earnings_growth and f.earnings_growth > 0:
            peg = round(f.forward_pe / (f.earnings_growth * 100), 2)

        # 52W position
        range_52w = p.high_52w - p.low_52w
        pct_52w = ((p.current_price - p.low_52w) / range_52w * 100) if range_52w > 0 else 50

        lines = [
            f"Stock: {bundle.symbol} ({bundle.company_name})",
            f"Sector: {f.sector or 'N/A'}  |  Industry: {f.industry or 'N/A'}",
            f"Current Price: ${p.current_price}  |  Change: {p.change_pct:+.2f}%",
            f"52-Week: ${p.low_52w} - ${p.high_52w} (currently at {pct_52w:.0f}% of range)",
            "",
            "=== Valuation ===",
            f"Market Cap: {fmt_large(f.market_cap)}",
            f"Trailing P/E: {f.trailing_pe or 'N/A'}  |  Forward P/E: {f.forward_pe or 'N/A'}",
            f"PEG Ratio: {peg}" if peg else "PEG Ratio: N/A",
            f"Price/Book: {f.price_to_book or 'N/A'}",
            "",
            "=== Growth & Profitability ===",
            f"Revenue Growth: {fmt_pct(f.revenue_growth)}  |  Earnings Growth: {fmt_pct(f.earnings_growth)}",
            f"Trailing EPS: {f.trailing_eps}  |  Forward EPS: {f.forward_eps}",
            f"Profit Margins: {fmt_pct(f.profit_margins)}  |  ROE: {fmt_pct(f.return_on_equity)}",
            f"Free Cash Flow: {fmt_large(f.free_cashflow)}",
            "",
            "=== Balance Sheet ===",
            f"Debt/Equity: {f.debt_to_equity or 'N/A'}  |  Beta: {f.beta or 'N/A'}",
            "",
            "=== Analyst Consensus ===",
            f"Target: ${f.analyst_target_mean}" if f.analyst_target_mean else "Target: N/A",
            f"Recommendation: {f.analyst_recommendation or 'N/A'}",
        ]

        # Smart money signals
        if f.institutional_pct or f.short_pct_float or f.insider_net_summary:
            lines.extend(["", "=== Smart Money ==="])
            if f.institutional_pct is not None:
                lines.append(f"Institutional Ownership: {f.institutional_pct:.1f}%")
            if f.short_pct_float is not None:
                lines.append(f"Short Interest: {f.short_pct_float:.1f}% of float")
            if f.insider_net_summary:
                lines.append(f"Insider Activity: {f.insider_net_summary}")

        # Technical context (brief — philosophy agents care more about value)
        lines.extend([
            "",
            "=== Technical Context (brief) ===",
            f"RSI: {t.rsi_14}  |  SMA20: {t.sma_20}  |  SMA50: {t.sma_50}",
            f"Above SMA20: {'Yes' if t.sma_20 and p.current_price > t.sma_20 else 'No'}",
            f"Above SMA50: {'Yes' if t.sma_50 and p.current_price > t.sma_50 else 'No'}",
        ])

        # Quarterly financials
        if f.quarterly_financials:
            lines.extend(["", "=== Quarterly Financials ===", f.quarterly_financials])

        # Market regime
        if hasattr(bundle, '_market_regime') and bundle._market_regime:
            r = bundle._market_regime
            lines.extend([
                "",
                f"=== Market Environment: {r.regime} ===",
                f"VIX: {r.vix_value} ({r.vix_level}) | SPY: {r.spy_trend}",
            ])

        lines.append(self.format_macro_context(bundle.macro))
        return "\n".join(lines)


class BuffettAgent(_PhilosophyAgent):
    def __init__(self, llm: LLMProvider, language: str = "en"):
        super().__init__(llm, "Warren Buffett", BUFFETT_PROMPT, role_name="philosopher_buffett", language=language)


class DamodaranAgent(_PhilosophyAgent):
    def __init__(self, llm: LLMProvider, language: str = "en"):
        super().__init__(llm, "Aswath Damodaran", DAMODARAN_PROMPT, role_name="philosopher_damodaran", language=language)


class CathieWoodAgent(_PhilosophyAgent):
    def __init__(self, llm: LLMProvider, language: str = "en"):
        super().__init__(llm, "Cathie Wood", CATHIE_WOOD_PROMPT, role_name="philosopher_wood", language=language)


class BurryAgent(_PhilosophyAgent):
    def __init__(self, llm: LLMProvider, language: str = "en"):
        super().__init__(llm, "Michael Burry", BURRY_PROMPT, role_name="philosopher_burry", language=language)


class LynchAgent(_PhilosophyAgent):
    def __init__(self, llm: LLMProvider, language: str = "en"):
        super().__init__(llm, "Peter Lynch", LYNCH_PROMPT, role_name="philosopher_lynch", language=language)


# ---------------------------------------------------------------------------
# Philosophy Debate Manager
# ---------------------------------------------------------------------------

PHILOSOPHY_AGENTS = [
    BuffettAgent, DamodaranAgent, CathieWoodAgent, BurryAgent, LynchAgent,
]


class PhilosophyDebateManager:
    """Runs all philosophy agents in parallel, synthesizes disagreements."""

    def __init__(self, llm: LLMProvider, language: str = "en"):
        self.agents = [cls(llm, language=language) for cls in PHILOSOPHY_AGENTS]

    def run_debate(self, bundle: StockAnalysisBundle) -> PhilosophyDebateResult:
        """Run all philosophy agents and synthesize."""
        analyses: list[PhilosophyAnalysis] = []

        # Run agents in parallel (5 agents)
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(agent.analyze, bundle): agent.name
                for agent in self.agents
            }
            for future in as_completed(futures):
                agent_name = futures[future]
                try:
                    result = future.result()
                    result.philosopher = agent_name.replace("_", " ").title()
                    analyses.append(result)
                    logger.info(f"    {agent_name}: {result.signal.value} ({result.confidence:.0%})")
                except Exception as e:
                    logger.warning(f"    {agent_name} failed: {e}")

        # Synthesize
        return self._synthesize(analyses)

    def _synthesize(self, analyses: list[PhilosophyAnalysis]) -> PhilosophyDebateResult:
        """Find consensus and disagreements across philosophy agents."""
        if not analyses:
            return PhilosophyDebateResult(
                analyses=[],
                synthesis="No philosophy agents completed successfully.",
            )

        # Count signals
        signal_counts: dict[str, int] = {}
        for a in analyses:
            signal_counts[a.signal.value] = signal_counts.get(a.signal.value, 0) + 1

        # Consensus
        majority_signal = max(signal_counts, key=signal_counts.get)  # type: ignore
        majority_count = signal_counts[majority_signal]
        total = len(analyses)

        consensus = None
        if majority_count >= total * 0.6:
            consensus = majority_signal

        # Find disagreements
        disagreements = []
        signals = {a.philosopher: a.signal.value for a in analyses}
        buy_group = [a for a in analyses if a.signal.value in ("BUY", "STRONG_BUY")]
        sell_group = [a for a in analyses if a.signal.value in ("SELL", "STRONG_SELL")]

        if buy_group and sell_group:
            buy_names = ", ".join(a.philosopher for a in buy_group)
            sell_names = ", ".join(a.philosopher for a in sell_group)
            disagreements.append(f"Bullish ({buy_names}) vs Bearish ({sell_names})")

            # Explain the root cause of disagreement
            for bull in buy_group:
                for bear in sell_group:
                    if bull.key_factors and bear.key_factors:
                        disagreements.append(
                            f"{bull.philosopher} focuses on: {bull.key_factors[0]} | "
                            f"{bear.philosopher} worries about: {bear.key_factors[0]}"
                        )

        # would_buy_at comparison
        buy_prices = [(a.philosopher, a.would_buy_at) for a in analyses if a.would_buy_at]
        if len(buy_prices) >= 2:
            buy_prices.sort(key=lambda x: x[1])  # type: ignore
            lowest = buy_prices[0]
            highest = buy_prices[-1]
            if lowest[1] and highest[1] and highest[1] / lowest[1] > 1.3:
                disagreements.append(
                    f"Price targets diverge: {lowest[0]} would buy at ${lowest[1]:.0f}, "
                    f"{highest[0]} at ${highest[1]:.0f}"
                )

        # Synthesis text
        lines = []
        for a in analyses:
            buy_at = f" (buy at ${a.would_buy_at:.0f})" if a.would_buy_at else ""
            lines.append(f"- **{a.philosopher}**: {a.signal.value} ({a.confidence:.0%}){buy_at} — {a.investment_thesis}")

        if consensus:
            consensus_text = f"Consensus: {consensus} ({majority_count}/{total} agree)"
        else:
            consensus_text = f"No consensus — split signals ({', '.join(f'{k}:{v}' for k, v in signal_counts.items())})"

        synthesis = f"{consensus_text}\n" + "\n".join(lines)

        return PhilosophyDebateResult(
            analyses=analyses,
            consensus_signal=consensus,
            key_disagreements=disagreements,
            synthesis=synthesis,
        )
