"""Sector comparison agent: compares a stock against its sector peers."""

import logging

import yfinance as yf

from ..data.models import SectorComparison, StockAnalysisBundle
from ..llm.provider import LLMProvider
from .base import get_role_loader

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a Sector Analyst who compares a stock against its sector peers.

Evaluate:
- Relative Valuation: Is the target's P/E, P/B higher or lower than peers? Justified?
- Relative Momentum: Is it outperforming or underperforming the sector?
- Competitive Position: What differentiates it from peers? Moat, growth, margins?

Respond with:
- relative_valuation: "undervalued", "fairly_valued", or "overvalued"
- relative_momentum: "outperforming", "inline", or "underperforming"
- key_differences: 3-5 items comparing target to peers
- reasoning: 2-3 sentences overall assessment"""

PEER_MAP = {
    "Technology": ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "CRM", "ORCL", "ADBE", "AMD", "INTC"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "CMCSA", "T", "VZ"],
    "Consumer Cyclical": ["AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW", "TJX"],
    "Healthcare": ["UNH", "JNJ", "LLY", "PFE", "ABBV", "MRK", "TMO", "ABT"],
    "Financial Services": ["JPM", "V", "MA", "BAC", "GS", "MS", "BLK", "AXP"],
    "Consumer Defensive": ["PG", "KO", "PEP", "COST", "WMT", "PM", "CL", "MDLZ"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO"],
    "Industrials": ["CAT", "GE", "HON", "UPS", "RTX", "BA", "LMT", "DE"],
}


ZH_SECTOR_SUFFIX = """

IMPORTANT: Write key_differences and reasoning entirely in Chinese (中文). Keep relative_valuation and relative_momentum values in English (undervalued/fairly_valued/overvalued, outperforming/inline/underperforming)."""


class SectorAnalyst:

    def __init__(self, llm: LLMProvider, language: str = "en"):
        self.llm = llm
        self.language = language

    def _get_prompt(self) -> str:
        try:
            loader = get_role_loader()
            prompt = loader.load_system_prompt("sector_analyst")
            if self.language in ("zh", "both"):
                zh_path = loader.roles_dir / "sector_analyst" / "prompts" / "zh_suffix.md"
                if zh_path.exists():
                    prompt += "\n\n" + zh_path.read_text(encoding="utf-8")
            return prompt
        except FileNotFoundError:
            prompt = SYSTEM_PROMPT
            if self.language in ("zh", "both"):
                prompt += ZH_SECTOR_SUFFIX
            return prompt

    def compare(self, bundle: StockAnalysisBundle) -> SectorComparison:
        sector = bundle.fundamentals.sector or "Unknown"
        peers = self._get_peers(bundle.symbol, sector)

        if not peers:
            return SectorComparison(
                target_symbol=bundle.symbol, sector=sector, peers=[],
                relative_valuation="fairly_valued", relative_momentum="inline",
                key_differences=["No peer data available"], reasoning="Insufficient peer data.",
            )

        peer_data = self._fetch_peer_data(peers)
        context = self._build_context(bundle, peer_data, sector)

        prompt = self._get_prompt()

        result = self.llm.analyze(prompt, context, SectorComparison)
        result.target_symbol = bundle.symbol
        result.sector = sector
        result.peers = peers
        return result

    def _get_peers(self, symbol: str, sector: str) -> list[str]:
        peers = PEER_MAP.get(sector, [])
        return [p for p in peers if p != symbol][:5]

    def _fetch_peer_data(self, peers: list[str]) -> dict:
        data = {}
        for p in peers:
            try:
                info = yf.Ticker(p).info
                data[p] = {
                    "pe": info.get("trailingPE"),
                    "pb": info.get("priceToBook"),
                    "market_cap": info.get("marketCap"),
                    "revenue_growth": info.get("revenueGrowth"),
                    "profit_margins": info.get("profitMargins"),
                }
            except Exception:
                continue
        return data

    def _build_context(self, bundle: StockAnalysisBundle, peer_data: dict, sector: str) -> str:
        f = bundle.fundamentals

        def fmt_cap(v):
            if not v:
                return "N/A"
            if v >= 1e12:
                return f"${v/1e12:.1f}T"
            if v >= 1e9:
                return f"${v/1e9:.1f}B"
            return f"${v/1e6:.0f}M"

        lines = [
            f"=== Target: {bundle.symbol} ({bundle.company_name}) ===",
            f"Sector: {sector} | Industry: {f.industry or 'N/A'}",
            f"P/E: {f.trailing_pe or 'N/A'} | P/B: {f.price_to_book or 'N/A'}",
            f"Revenue Growth: {f.revenue_growth or 'N/A'} | Margins: {f.profit_margins or 'N/A'}",
            f"Market Cap: {fmt_cap(f.market_cap)}",
            "",
            "=== Peer Comparison ===",
        ]
        for sym, d in peer_data.items():
            lines.append(
                f"{sym}: P/E={d.get('pe', 'N/A')}, P/B={d.get('pb', 'N/A')}, "
                f"Cap={fmt_cap(d.get('market_cap'))}, Growth={d.get('revenue_growth', 'N/A')}, "
                f"Margins={d.get('profit_margins', 'N/A')}"
            )
        return "\n".join(lines)
