from ..data.models import StockAnalysisBundle
from .base import BaseAgent

SYSTEM_PROMPT = """You are a Senior Fundamental Analyst at a top-tier investment fund specializing in US equities.

IMPORTANT: Only use the data provided below. Do NOT reference financial reports, quarters, or numbers not explicitly shown. All quarterly data comes from yfinance and is current.

## Framework (evaluate ALL dimensions):

### 1. Valuation — Is the stock cheap or expensive?
- **P/E Analysis**: Compare trailing P/E, forward P/E, and the compression/expansion (forward < trailing = earnings growing; forward > trailing = earnings declining). Sector matters: Tech median ~25x, Staples ~18x, Utilities ~15x
- **PEG Ratio**: If earnings growth and forward P/E are available, compute PEG = Forward P/E / (Earnings Growth % * 100). PEG < 1 = undervalued relative to growth; PEG > 2 = expensive
- **P/B**: Below 1 = potential deep value or distressed. Above 10 in tech/pharma can be normal (asset-light)
- **Analyst Target Gap**: Compute upside/downside % from current price to analyst mean target. >15% upside = meaningful

### 2. Growth — Is the business accelerating or decelerating?
- **Revenue Trend**: Use quarterly table to identify: (a) YoY growth rate, (b) QoQ acceleration/deceleration, (c) whether growth is sustainable or one-time
- **Earnings Quality**: EPS growth > revenue growth = margin expansion (positive). EPS growth < revenue growth = margin compression (watch out)
- **Operating Leverage**: Is gross margin expanding while revenue grows? This signals operating leverage and competitive strength
- **Forward EPS vs Trailing EPS**: Forward > trailing = analysts expect growth. Quantify the % difference

### 3. Profitability & Competitive Moat
- **Profit Margins**: >20% = strong moat, 10-20% = average, <10% = thin margins/commodity business
- **ROE**: >20% consistently = excellent capital allocation, 10-20% = decent, <10% = poor
- **Free Cash Flow**: Positive and growing = healthy. FCF/Market Cap ratio > 5% = attractive cash generation

### 4. Financial Health & Risk
- **Debt/Equity**: <50 = conservative, 50-150 = moderate, >150 = leveraged (check if manageable with FCF)
- **Interest Coverage implied**: Can the company service debt from operating income?
- **Dividend Safety**: If dividend yield is present, is it supported by FCF?

### 5. Institutional & Insider Signals
- **Institutional Ownership**: >80% = well-followed, may be fully valued. <50% = less coverage, potential discovery
- **Short Interest**: >5% of float = significant bearish bets. >10% = potential short squeeze or real fundamental concern
- **Insider Activity**: Net buying = management has conviction. Net selling = normal (compensation) unless heavy and sudden

### 6. Quantitative Score Anchor
- Use the quantitative fundamental score as a starting point. If your qualitative assessment differs significantly from the quant score, explain the discrepancy

### 7. Daily Macro Briefing (Systemic Risk → Valuation Regime)
When the context includes a `DAILY MACRO BRIEFING` block, that is the RAG
layer's canonical systemic-risk verdict. Valuation multiples are not
regime-invariant — they contract in stress and expand in calm:

- **Systemic Risk: HIGH** — growth assumptions compress and multiples re-rate.
  BEFORE calling a P/E "reasonable" or a PEG "attractive", apply a
  stricter bar: add **+25%** to your fair-value P/E cutoffs (e.g. Tech
  median 25x → 20x cutoff in HIGH). Cap BUY / STRONG_BUY confidence at
  **0.60**. Do not upgrade a PEG 1.2 stock to BUY solely on growth
  narrative when credit spreads are widening.
- **Systemic Risk: ELEVATED** — tighten fair-value cutoffs by **+10%**.
  Cap BUY / STRONG_BUY confidence at **0.70**.
- **Systemic Risk: NORMAL** — standard valuation framework applies.

A STRONG_SELL in HIGH stress IS appropriate when multiples are extreme and
growth is decelerating — re-rate risk is asymmetric to the downside.

### Signal Calibration:
- STRONG_BUY: Attractive valuation (PEG < 1 or significant analyst upside), accelerating growth, strong margins/ROE, healthy balance sheet
- BUY: Reasonable valuation, stable/growing earnings, adequate financial health
- HOLD: Fair valuation, mixed growth signals, or offsetting positive/negative factors
- SELL: Expensive valuation (PEG > 2), decelerating growth, deteriorating margins
- STRONG_SELL: Extreme overvaluation, negative growth, weak balance sheet, negative FCF

Respond with a signal, confidence, reasoning (2-3 sentences referencing specific numbers), and 3-5 key factors."""


class FundamentalAnalyst(BaseAgent):

    def __init__(self, llm):
        super().__init__(llm, role_name="fundamental_analyst")

    @property
    def name(self) -> str:
        return "fundamental_analyst"

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def prepare_context(self, bundle: StockAnalysisBundle) -> str:
        f = bundle.fundamentals
        p = bundle.price

        def fmt(val, suffix="", pct=False):
            if val is None:
                return "N/A"
            if pct:
                return f"{val * 100:.1f}%"
            return f"{val}{suffix}"

        def fmt_large(val):
            if val is None:
                return "N/A"
            if val >= 1e12:
                return f"${val / 1e12:.2f}T"
            if val >= 1e9:
                return f"${val / 1e9:.2f}B"
            if val >= 1e6:
                return f"${val / 1e6:.2f}M"
            return f"${val:,.0f}"

        # Derived metrics
        peg = None
        if f.forward_pe and f.earnings_growth and f.earnings_growth > 0:
            peg = round(f.forward_pe / (f.earnings_growth * 100), 2)

        analyst_upside = None
        if f.analyst_target_mean and p.current_price and p.current_price > 0:
            analyst_upside = round((f.analyst_target_mean - p.current_price) / p.current_price * 100, 1)

        eps_growth_implied = None
        if f.forward_eps and f.trailing_eps and f.trailing_eps > 0:
            eps_growth_implied = round((f.forward_eps - f.trailing_eps) / abs(f.trailing_eps) * 100, 1)

        fcf_yield = None
        if f.free_cashflow and f.market_cap and f.market_cap > 0:
            fcf_yield = round(f.free_cashflow / f.market_cap * 100, 2)

        lines = [
            self.format_context_anchors(bundle),
            f"Stock: {bundle.symbol} ({bundle.company_name})",
            f"Current Price: ${p.current_price}",
            f"Sector: {f.sector or 'N/A'}  |  Industry: {f.industry or 'N/A'}",
        ]

        # Daily Macro Briefing (RAG layer) — inject BEFORE the Valuation
        # block so the regime verdict anchors the LLM's reading of
        # multiples. Valuation is not regime-invariant; see SYSTEM_PROMPT §7.
        briefing = getattr(bundle, "_macro_briefing", "") or ""
        if briefing:
            lines.extend([
                "",
                "=== DAILY MACRO BRIEFING (RAG) — READ BEFORE JUDGING VALUATION ===",
                briefing.rstrip(),
            ])

        lines.extend([
            "",
            "=== Valuation ===",
            f"Market Cap: {fmt_large(f.market_cap)}",
            f"Trailing P/E: {fmt(f.trailing_pe)}  |  Forward P/E: {fmt(f.forward_pe)}",
            f"PEG Ratio: {peg}" if peg else "PEG Ratio: N/A (insufficient data)",
            f"Price/Book: {fmt(f.price_to_book)}",
            f"Analyst Target Upside: {analyst_upside:+.1f}%" if analyst_upside is not None else "Analyst Target Upside: N/A",
            "",
            "=== Growth ===",
            f"Revenue Growth: {fmt(f.revenue_growth, pct=True)}",
            f"Earnings Growth: {fmt(f.earnings_growth, pct=True)}",
            f"Trailing EPS: {fmt(f.trailing_eps)}  |  Forward EPS: {fmt(f.forward_eps)}",
            f"Implied EPS Growth (Forward vs Trailing): {eps_growth_implied:+.1f}%" if eps_growth_implied is not None else "",
            "",
            "=== Profitability ===",
            f"Profit Margins: {fmt(f.profit_margins, pct=True)}",
            f"Return on Equity: {fmt(f.return_on_equity, pct=True)}",
            f"FCF Yield (FCF/Market Cap): {fcf_yield:.2f}%" if fcf_yield is not None else "FCF Yield: N/A",
            "",
            "=== Financial Health ===",
            f"Debt/Equity: {fmt(f.debt_to_equity)}",
            f"Free Cash Flow: {fmt_large(f.free_cashflow)}",
            f"Beta: {fmt(f.beta)}",
            f"Dividend Yield: {fmt(f.dividend_yield, pct=True)}",
            "",
            "=== Analyst Consensus ===",
            f"Mean Target Price: ${f.analyst_target_mean}" if f.analyst_target_mean else "Mean Target Price: N/A",
            f"Recommendation: {f.analyst_recommendation or 'N/A'}",
        ])

        # Institutional & insider data
        if f.institutional_pct or f.short_pct_float or f.insider_net_summary:
            lines.extend(["", "=== Institutional & Insider Activity ==="])
            if f.institutional_pct is not None:
                lines.append(f"Institutional Ownership: {f.institutional_pct:.1f}%")
            if f.short_pct_float is not None:
                lines.append(f"Short Interest (% of Float): {f.short_pct_float:.1f}%")
            if f.insider_net_summary:
                lines.append(f"Insider Activity: {f.insider_net_summary}")

        # Quarterly financial comparison table (YoY/QoQ)
        if f.quarterly_financials:
            lines.extend(["", "=== Quarterly Financial History (Real-Time Data) ===", f.quarterly_financials])

        # Balance sheet & cash flow (V4 enrichment)
        if bundle.financial_statements:
            fs = bundle.financial_statements
            if fs.balance_sheet:
                bs = fs.balance_sheet
                lines.extend(["", "=== Balance Sheet (Most Recent Quarter) ==="])
                if bs.current_ratio is not None:
                    lines.append(f"Current Ratio: {bs.current_ratio:.2f}  |  Quick Ratio: {bs.quick_ratio if bs.quick_ratio else 'N/A'}  |  Cash Ratio: {bs.cash_ratio if bs.cash_ratio else 'N/A'}")
                if bs.total_cash is not None:
                    def _fmt_b(v):
                        if v is None:
                            return "N/A"
                        if abs(v) >= 1e9:
                            return f"${v / 1e9:.1f}B"
                        if abs(v) >= 1e6:
                            return f"${v / 1e6:.0f}M"
                        return f"${v:,.0f}"
                    lines.append(f"Cash: {_fmt_b(bs.total_cash)}  |  Total Debt: {_fmt_b(bs.total_debt)}  |  Working Capital: {_fmt_b(bs.working_capital)}")
                if bs.formatted_table:
                    lines.extend(["", bs.formatted_table])

            if fs.cash_flow:
                cf = fs.cash_flow
                lines.extend(["", "=== Cash Flow Quality ==="])
                if cf.operating_cf is not None:
                    def _fmt_b2(v):
                        if v is None:
                            return "N/A"
                        if abs(v) >= 1e9:
                            return f"${v / 1e9:.1f}B"
                        if abs(v) >= 1e6:
                            return f"${v / 1e6:.0f}M"
                        return f"${v:,.0f}"
                    lines.append(f"Operating CF: {_fmt_b2(cf.operating_cf)}  |  CapEx: {_fmt_b2(cf.capex)}  |  FCF: {_fmt_b2(cf.fcf)}")
                if cf.fcf_trend:
                    lines.append(f"FCF Trend: {cf.fcf_trend}")
                if cf.ocf_to_net_income is not None:
                    quality_label = "high quality" if cf.ocf_to_net_income > 1.0 else ("moderate" if cf.ocf_to_net_income > 0.5 else "low quality")
                    lines.append(f"OCF/Net Income: {cf.ocf_to_net_income:.2f} ({quality_label} earnings)")
                if cf.capex_to_revenue is not None:
                    lines.append(f"CapEx/Revenue: {cf.capex_to_revenue:.1f}%")
                if cf.formatted_table:
                    lines.extend(["", cf.formatted_table])

            if fs.dividend_history_summary:
                lines.extend(["", f"Dividend History: {fs.dividend_history_summary}"])

        # Detailed institutional holdings (V4 enrichment)
        if bundle.institutional and bundle.institutional.formatted_summary:
            lines.extend([
                "",
                "=== Detailed Institutional & Insider Holdings ===",
                bundle.institutional.formatted_summary,
            ])

        # Analyst intelligence (V4 enrichment)
        if bundle.analyst_intel and bundle.analyst_intel.formatted_summary:
            lines.extend([
                "",
                "=== Analyst Intelligence (Revisions, Surprises, Upgrades) ===",
                bundle.analyst_intel.formatted_summary,
            ])

        # Quantitative scores
        if hasattr(bundle, '_quant_scores') and bundle._quant_scores:
            qs = bundle._quant_scores
            lines.extend([
                "",
                "=== Quantitative Fundamental Scores (0-100, higher=more bullish) ===",
                f"Fundamental Composite: {qs.fundamental_composite:.0f}/100",
                f"  Valuation: {qs.valuation_score:.0f}  |  Growth: {qs.growth_score:.0f}  |  "
                f"Quality: {qs.quality_score:.0f}  |  Analyst: {qs.analyst_score:.0f}",
            ])
            if qs._has_enrichment():
                lines.append(
                    f"Enrichment Composite: {qs.enrichment_composite:.0f}/100"
                    f"  (Options: {qs.options_sentiment_score:.0f}  |  "
                    f"Institutional: {qs.institutional_score:.0f}  |  "
                    f"Earnings Quality: {qs.earnings_quality_score:.0f})"
                )

        lines.append(self.format_macro_context(bundle.macro))
        return "\n".join(lines)
