"""Institutional and insider holdings fetcher.

Uses yfinance's institutional_holders, mutualfund_holders, insider_roster_holders,
and major_holders APIs for detailed ownership analysis.
"""

import logging
from typing import Optional

import yfinance as yf

from .models import InstitutionalData, InstitutionalHolder, InsiderRosterEntry

logger = logging.getLogger(__name__)


class InstitutionalDataFetcher:
    """Fetches detailed institutional, mutual fund, and insider holdings."""

    def fetch(self, symbol: str) -> InstitutionalData:
        """Fetch institutional and insider holdings data."""
        ticker = yf.Ticker(symbol)

        top_institutions = self._fetch_institutional_holders(ticker, symbol)
        top_mutual_funds = self._fetch_mutual_fund_holders(ticker, symbol)
        insider_roster = self._fetch_insider_roster(ticker, symbol)
        major_summary = self._fetch_major_holders(ticker, symbol)

        formatted = self._build_summary(
            top_institutions, top_mutual_funds, insider_roster, major_summary,
        )

        return InstitutionalData(
            symbol=symbol,
            top_institutions=top_institutions,
            top_mutual_funds=top_mutual_funds,
            insider_roster=insider_roster,
            major_holders_summary=major_summary,
            formatted_summary=formatted,
        )

    def _fetch_institutional_holders(self, ticker, symbol: str) -> list[InstitutionalHolder]:
        """Top 10 institutional holders."""
        try:
            df = ticker.institutional_holders
            if df is None or df.empty:
                return []

            holders = []
            for _, row in df.head(10).iterrows():
                holders.append(InstitutionalHolder(
                    name=str(row.get("Holder", row.get("holder", "Unknown"))),
                    shares=self._safe_int(row.get("Shares", row.get("shares"))),
                    pct_held=self._safe_float(row.get("pctHeld", row.get("% Out", row.get("pct_held")))),
                    value=self._safe_float(row.get("Value", row.get("value"))),
                    date_reported=str(row.get("Date Reported", row.get("date_reported", "")))[:10],
                ))
            return holders

        except Exception as e:
            logger.debug(f"Institutional holders fetch failed for {symbol}: {e}")
            return []

    def _fetch_mutual_fund_holders(self, ticker, symbol: str) -> list[InstitutionalHolder]:
        """Top 10 mutual fund holders."""
        try:
            df = ticker.mutualfund_holders
            if df is None or df.empty:
                return []

            holders = []
            for _, row in df.head(10).iterrows():
                holders.append(InstitutionalHolder(
                    name=str(row.get("Holder", row.get("holder", "Unknown"))),
                    shares=self._safe_int(row.get("Shares", row.get("shares"))),
                    pct_held=self._safe_float(row.get("pctHeld", row.get("% Out", row.get("pct_held")))),
                    value=self._safe_float(row.get("Value", row.get("value"))),
                    date_reported=str(row.get("Date Reported", row.get("date_reported", "")))[:10],
                ))
            return holders

        except Exception as e:
            logger.debug(f"Mutual fund holders fetch failed for {symbol}: {e}")
            return []

    def _fetch_insider_roster(self, ticker, symbol: str) -> list[InsiderRosterEntry]:
        """Insider roster with positions and holdings."""
        try:
            df = ticker.insider_roster_holders
            if df is None or df.empty:
                return []

            roster = []
            for _, row in df.head(10).iterrows():
                roster.append(InsiderRosterEntry(
                    name=str(row.get("Name", row.get("name", "Unknown"))),
                    title=str(row.get("Position", row.get("position", ""))) or None,
                    shares_held=self._safe_int(row.get("Shares Owned Directly", row.get("positionDirect", row.get("shares")))),
                    latest_transaction=str(row.get("Latest Transaction", row.get("latestTransDate", ""))) or None,
                    latest_date=str(row.get("Date", row.get("positionDirectDate", "")))[:10] if row.get("Date", row.get("positionDirectDate")) else None,
                ))
            return roster

        except Exception as e:
            logger.debug(f"Insider roster fetch failed for {symbol}: {e}")
            return []

    def _fetch_major_holders(self, ticker, symbol: str) -> Optional[str]:
        """Major holders breakdown (% insiders, institutions, etc.)."""
        try:
            df = ticker.major_holders
            if df is None or df.empty:
                return None

            # yfinance returns a DataFrame with index=Breakdown, column=Value
            # or with columns [Value, Breakdown] depending on version
            parts = []
            if "Breakdown" in df.columns and "Value" in df.columns:
                for _, row in df.iterrows():
                    label = str(row["Breakdown"])
                    val = row["Value"]
                    parts.append(self._format_holder_entry(label, val))
            elif df.index.name == "Breakdown" or "Breakdown" in str(df.index.name or ""):
                for label, val in df["Value"].items():
                    parts.append(self._format_holder_entry(str(label), val))
            else:
                # Fallback: index is the label, first column is the value
                for label in df.index:
                    val = df.iloc[df.index.get_loc(label), 0]
                    parts.append(self._format_holder_entry(str(label), val))

            return " | ".join(p for p in parts if p) or None

        except Exception as e:
            logger.debug(f"Major holders fetch failed for {symbol}: {e}")
            return None

    @staticmethod
    def _format_holder_entry(label: str, val) -> str:
        """Format a single major_holders entry as a human-readable string."""
        try:
            f = float(val)
        except (ValueError, TypeError):
            return f"{label}: {val}"
        # Percentage fields
        if "Percent" in label or "percent" in label or "Held" in label:
            return f"{label}: {f:.2%}"
        # Count fields
        if "Count" in label or "count" in label:
            return f"{label}: {int(f):,}"
        return f"{label}: {val}"

    def _build_summary(
        self,
        institutions: list[InstitutionalHolder],
        mutual_funds: list[InstitutionalHolder],
        insider_roster: list[InsiderRosterEntry],
        major_summary: Optional[str],
    ) -> str:
        """Build LLM-ready summary of all holdings data."""
        lines = []

        if major_summary:
            lines.append(f"Major Holders: {major_summary}")

        if institutions:
            lines.append(f"\nTop Institutional Holders ({len(institutions)}):")
            for h in institutions[:5]:
                pct = f" ({h.pct_held:.1%})" if h.pct_held else ""
                val = f" ${h.value / 1e9:.1f}B" if h.value and h.value >= 1e9 else (
                    f" ${h.value / 1e6:.0f}M" if h.value and h.value >= 1e6 else ""
                )
                lines.append(f"  - {h.name}{pct}{val}")

        if mutual_funds:
            lines.append(f"\nTop Mutual Fund Holders ({len(mutual_funds)}):")
            for h in mutual_funds[:5]:
                pct = f" ({h.pct_held:.1%})" if h.pct_held else ""
                lines.append(f"  - {h.name}{pct}")

        if insider_roster:
            lines.append(f"\nInsider Roster ({len(insider_roster)}):")
            for ins in insider_roster[:5]:
                title = f" ({ins.title})" if ins.title else ""
                shares = f" — {ins.shares_held:,} shares" if ins.shares_held else ""
                txn = f" | Last: {ins.latest_transaction}" if ins.latest_transaction else ""
                lines.append(f"  - {ins.name}{title}{shares}{txn}")

        return "\n".join(lines) if lines else "No institutional/insider data available"

    @staticmethod
    def _safe_float(val) -> Optional[float]:
        try:
            if val is None:
                return None
            f = float(val)
            return f if f == f else None  # NaN check
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _safe_int(val) -> Optional[int]:
        try:
            if val is None:
                return None
            return int(float(val))
        except (ValueError, TypeError):
            return None
