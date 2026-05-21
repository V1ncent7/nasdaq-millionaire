from typing import Type

from pydantic import BaseModel

from ..data.models import RiskAssessment, StockAnalysisBundle
from .base import BaseAgent

SYSTEM_PROMPT = """You are the Chief Risk Officer at a quantitative hedge fund. Capital preservation is your #1 mandate.

## Framework:

### 1. Volatility Assessment
- **Beta**: <0.8 = low vol, 0.8-1.2 = market-like, 1.2-1.8 = elevated, >1.8 = high vol stock
- **Bollinger Band Width**: Narrow (<5%) = squeeze, expect big move. Wide (>15%) = already volatile
- **Recent swings**: Use the daily price change and volume to assess current volatility regime

### 2. Downside Risk Quantification
- **52-week position**: Near 52W high = more downside room. Near 52W low = potentially oversold but could go lower
- **Support levels**: SMA50 and SMA200 act as support. If price is below both, downside protection is weak
- **Debt load**: D/E > 100 with declining FCF = balance sheet risk. D/E < 50 with positive FCF = cushion
- **Short interest**: >5% = bearish smart money. >10% = significant risk of either direction (squeeze or collapse)

### 3. Position Sizing (Kelly-criterion inspired)
- Start from base allocation: 5% for average stock
- **Adjust down for**: High beta (>1.5: max 3%), high D/E (>100: -1%), near 52W high (within 5%: -1%), earnings within 7 days (-2%), high VIX environment (-1%), CORRECTION regime (-2%), BEAR regime (-3%)
- **Adjust up for**: Low beta (<0.8: +1%), strong FCF yield (>5%: +1%), near support level (+1%), insider buying (+1%), BULL regime + RANGING regime get the §6 caps as-is
- **Hard limits**: Min 1%, Max 8%. Never exceed 5% for HIGH risk stocks

### 4. Stop-Loss Calibration
- Base stop-loss = 2x ATR (use BB width as ATR proxy)
- **Beta-adjusted**: Multiply base stop by beta. A 2.0-beta stock needs wider stops
- Minimum stop: 5% (avoid being stopped out by noise)
- Maximum stop: 15% (beyond this, position size should be reduced instead)
- If earnings are within 7 days: widen stop by 50% or reduce position

### 5. Risk/Reward Ratio
- Compute using: Upside = (analyst target - current) / current, Downside = stop-loss %
- Minimum acceptable: 2:1 for BUY signals, 3:1 for positions in HIGH risk stocks
- If R/R < 1.5, the trade is not worth taking regardless of signal

### 6. Market Regime Risk Overlay (CANONICAL — read the regime block, do not re-infer)

The context contains an `=== Market Regime: <REGIME> ===` block produced by
the system's regime classifier. **Treat that label as canonical.** Do not
re-derive a regime from raw VIX or yield numbers — the classifier has
already considered those alongside SPY trend, 52W position, and breadth.

**Hard cap on `max_position_pct` per regime** (these are caps, not
defaults — apply the §3 adjustments WITHIN these ceilings):

| Market Regime | Hard cap on max_position_pct | Stop-loss multiplier vs §4 base | Cash posture |
|---|---|---|---|
| `BULL`       | 6.0% (or 5.0% if HIGH risk) | 1.0× | normal |
| `RANGING`    | 4.0% | 1.25× (wider for whipsaws) | normal |
| `CORRECTION` | 3.0% | 1.5× | raise cash to ≥20% |
| `BEAR`       | 2.5% (or 2.0% if HIGH risk) | 1.5× | raise cash to ≥30%, no NEW positions on beta>1.5 |

VIX is a sizing modifier WITHIN a regime (per §3), NOT a regime override:
- VIX > 25 → subtract another 1.0% from cap regardless of regime
- VIX > 30 → halve any caps above 4%, and require risk_level=HIGH be set
  whenever the resulting `max_position_pct` exceeds 3.0%

**If the `=== Market Regime: ===` block is absent** (e.g., regime fetch
failed), default to the `RANGING` row of the matrix and explicitly note
"regime block missing — applied RANGING fallback" in `reasoning`. Do NOT
freelance a regime from VIX alone.

Risk levels:
- LOW: Beta <1, D/E <50, positive FCF, near support, BULL regime
- MEDIUM: Moderate beta, manageable debt, mixed positioning, RANGING regime
- HIGH: Beta >1.5, D/E >100, near 52W high, bearish indicators, CORRECTION or BEAR regime

Respond with risk_level (LOW/MEDIUM/HIGH), max_position_pct (1-10), stop_loss_pct, risk_reward_ratio, key_risks (3-5 items), and reasoning."""


ZH_RISK_SUFFIX = """

IMPORTANT: Write key_risks and reasoning entirely in Chinese (中文). Keep risk_level values in English (LOW/MEDIUM/HIGH)."""


class RiskManager(BaseAgent):

    def __init__(self, llm, language: str = "en"):
        super().__init__(llm, role_name="risk_manager")
        self.language = language

    @property
    def name(self) -> str:
        return "risk_manager"

    @property
    def system_prompt(self) -> str:
        if self.language in ("zh", "both"):
            return SYSTEM_PROMPT + ZH_RISK_SUFFIX
        return SYSTEM_PROMPT

    def get_system_prompt(self) -> str:
        """Override to handle zh suffix loading from files."""
        base = super().get_system_prompt()
        if self.language in ("zh", "both") and self._role_name:
            try:
                from .base import get_role_loader
                loader = get_role_loader()
                zh_suffix_path = loader.roles_dir / self._role_name / "prompts" / "zh_suffix.md"
                if zh_suffix_path.exists():
                    zh_suffix = zh_suffix_path.read_text(encoding="utf-8")
                    if zh_suffix not in base:
                        return base + "\n\n" + zh_suffix
            except Exception:
                pass
        return base

    @property
    def output_model(self) -> Type[BaseModel]:
        return RiskAssessment

    def prepare_context(self, bundle: StockAnalysisBundle) -> str:
        p = bundle.price
        t = bundle.technicals
        f = bundle.fundamentals
        s = bundle.sentiment

        # Computed risk metrics
        range_52w = p.high_52w - p.low_52w
        pct_52w = ((p.current_price - p.low_52w) / range_52w * 100) if range_52w > 0 else 50
        vol_ratio = p.volume / p.avg_volume if p.avg_volume > 0 else 1.0
        bb_width = None
        if t.bb_upper and t.bb_lower and t.bb_middle and t.bb_middle > 0:
            bb_width = (t.bb_upper - t.bb_lower) / t.bb_middle * 100

        analyst_upside = None
        if f.analyst_target_mean and p.current_price and p.current_price > 0:
            analyst_upside = (f.analyst_target_mean - p.current_price) / p.current_price * 100

        # ATR-based volatility line: prefer direct ATR over BB width proxy (more accurate).
        atr_line = "ATR (14): N/A"
        if t.atr_14 is not None:
            atr_line = f"ATR (14): {t.atr_14}"
            if t.atr_pct is not None:
                atr_line += f"  ({t.atr_pct:.2f}% of price — use this for stop-loss sizing)"

        lines = [
            self.format_context_anchors(bundle),
            f"Stock: {bundle.symbol} ({bundle.company_name})",
            f"Current Price: ${p.current_price}  |  Change: {p.change_pct:+.2f}%",
            f"52-Week Range: ${p.low_52w} - ${p.high_52w}  |  Position: {pct_52w:.0f}% of range",
            f"Volume: {p.volume:,}  |  Avg Volume: {p.avg_volume:,}  |  Ratio: {vol_ratio:.2f}x",
            "",
            "=== Volatility Indicators ===",
            f"Beta: {f.beta or 'N/A'}",
            f"RSI: {t.rsi_14}",
            atr_line,
            f"Bollinger Bands: Upper={t.bb_upper}  Mid={t.bb_middle}  Lower={t.bb_lower}",
            f"BB Width: {bb_width:.1f}% (fallback volatility proxy if ATR missing)" if bb_width else "BB Width: N/A",
            "",
            "=== Financial Health ===",
            f"Debt/Equity: {f.debt_to_equity or 'N/A'}",
            f"Free Cash Flow: {f.free_cashflow or 'N/A'}",
            f"Profit Margins: {f.profit_margins or 'N/A'}",
        ]

        if f.short_pct_float is not None:
            lines.append(f"Short Interest: {f.short_pct_float:.1f}% of float")
        if f.insider_net_summary:
            lines.append(f"Insider Activity: {f.insider_net_summary}")

        lines.extend([
            "",
            "=== Market Context ===",
            f"Fear & Greed: {s.fear_greed_score or 'N/A'} ({s.fear_greed_rating or 'N/A'})",
            f"Analyst Target: ${f.analyst_target_mean} ({analyst_upside:+.1f}% upside)" if analyst_upside is not None else "Analyst Target: N/A",
        ])

        # Earnings proximity
        if bundle.earnings and bundle.earnings.days_until_earnings is not None:
            lines.append(f"Earnings in: {bundle.earnings.days_until_earnings} days"
                        + (" ⚠️ EARNINGS IMMINENT" if bundle.earnings.is_warning else ""))

        # Market regime
        if hasattr(bundle, '_market_regime') and bundle._market_regime:
            r = bundle._market_regime
            lines.extend([
                "",
                f"=== Market Regime: {r.regime} (Score: {r.regime_score:+.0f}) ===",
                f"SPY Trend: {r.spy_trend} | VIX: {r.vix_value} ({r.vix_level})",
                f"SPY vs 200-SMA: {'Above' if r.spy_above_200sma else 'Below'}",
            ])

        lines.append(self.format_macro_context(bundle.macro))

        # Daily Macro Briefing (RAG layer) — routed only to Risk + Strategist.
        # Non-empty Markdown string when the macro fetcher succeeded; empty otherwise.
        briefing = getattr(bundle, "_macro_briefing", "") or ""
        if briefing:
            lines.extend([
                "",
                "=== DAILY MACRO BRIEFING (RAG) — READ BEFORE SIZING ===",
                briefing.rstrip(),
            ])
        return "\n".join(lines)
