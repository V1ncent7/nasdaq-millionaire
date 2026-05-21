"""Analyst intelligence fetcher — EPS revisions, earnings surprises, upgrades/downgrades.

Uses yfinance's eps_revisions, earnings_history, upgrades_downgrades, and
recommendations_summary APIs for comprehensive analyst sentiment tracking.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

import yfinance as yf

from .models import AnalystIntelligence, EarningsSurprise, UpgradeDowngrade

logger = logging.getLogger(__name__)


class AnalystIntelligenceFetcher:
    """Fetches aggregated analyst intelligence data."""

    def fetch(self, symbol: str) -> AnalystIntelligence:
        """Fetch analyst intelligence for a symbol."""
        ticker = yf.Ticker(symbol)

        eps_summary = self._fetch_eps_revisions(ticker, symbol)
        surprises, beat_rate, avg_surprise = self._fetch_earnings_history(ticker, symbol)
        upgrades, net_upgrades = self._fetch_upgrades_downgrades(ticker, symbol)
        recs_dist = self._fetch_recommendations_summary(ticker, symbol)

        formatted = self._build_summary(
            eps_summary, beat_rate, avg_surprise, net_upgrades, recs_dist,
        )

        return AnalystIntelligence(
            symbol=symbol,
            eps_revisions_summary=eps_summary,
            earnings_surprises=surprises,
            beat_rate=beat_rate,
            avg_surprise_pct=avg_surprise,
            upgrades_downgrades=upgrades,
            net_upgrades_90d=net_upgrades,
            recommendations_dist=recs_dist,
            formatted_summary=formatted,
        )

    def _fetch_eps_revisions(self, ticker, symbol: str) -> Optional[str]:
        """Summarize EPS revision trends."""
        try:
            rev = ticker.eps_revisions
            if rev is None or rev.empty:
                return None

            lines = []
            for period in rev.columns:
                period_data = rev[period]
                up = None
                down = None
                for idx_name in period_data.index:
                    val = period_data[idx_name]
                    if val is not None and val == val:
                        idx_lower = str(idx_name).lower()
                        if "up" in idx_lower:
                            up = int(val)
                        elif "down" in idx_lower:
                            down = int(val)

                if up is not None or down is not None:
                    up_str = str(up) if up is not None else "?"
                    down_str = str(down) if down is not None else "?"
                    net = (up or 0) - (down or 0)
                    direction = "positive" if net > 0 else ("negative" if net < 0 else "neutral")
                    lines.append(f"{period}: {up_str} up / {down_str} down (net: {net:+d}, {direction})")

            return "; ".join(lines) if lines else None

        except Exception as e:
            logger.debug(f"EPS revisions fetch failed for {symbol}: {e}")
            return None

    def _fetch_earnings_history(
        self, ticker, symbol: str,
    ) -> tuple[list[EarningsSurprise], Optional[float], Optional[float]]:
        """Fetch earnings surprise history with beat rate and avg surprise."""
        try:
            hist = ticker.earnings_history
            if hist is None or hist.empty:
                return [], None, None

            surprises = []
            beats = 0
            total = 0
            surprise_pcts = []

            for _, row in hist.iterrows():
                estimated = self._safe_float(row.get("epsEstimate", row.get("Earnings Estimate")))
                actual = self._safe_float(row.get("epsActual", row.get("Reported EPS")))
                surprise = self._safe_float(row.get("surprisePercent", row.get("Surprise(%)")))

                # Try to compute surprise if not provided
                if surprise is None and estimated and actual and estimated != 0:
                    surprise = round((actual - estimated) / abs(estimated) * 100, 2)

                date_val = row.get("quarter", row.get("Earnings Date", row.name))
                date_str = str(date_val)[:10] if date_val is not None else None

                surprises.append(EarningsSurprise(
                    date=date_str,
                    estimated_eps=estimated,
                    actual_eps=actual,
                    surprise_pct=surprise,
                ))

                if actual is not None and estimated is not None:
                    total += 1
                    if actual >= estimated:
                        beats += 1
                    if surprise is not None:
                        surprise_pcts.append(surprise)

            beat_rate = round(beats / total * 100, 1) if total > 0 else None
            avg_surprise = round(sum(surprise_pcts) / len(surprise_pcts), 2) if surprise_pcts else None

            return surprises, beat_rate, avg_surprise

        except Exception as e:
            logger.debug(f"Earnings history fetch failed for {symbol}: {e}")
            return [], None, None

    def _fetch_upgrades_downgrades(
        self, ticker, symbol: str,
    ) -> tuple[list[UpgradeDowngrade], Optional[int]]:
        """Fetch recent upgrades/downgrades and compute net 90-day change."""
        try:
            ud = ticker.upgrades_downgrades
            if ud is None or ud.empty:
                return [], None

            cutoff = datetime.now() - timedelta(days=90)
            upgrades_list = []
            net_90d = 0

            for idx, row in ud.iterrows():
                # Index is typically the date
                try:
                    if hasattr(idx, 'to_pydatetime'):
                        dt = idx.to_pydatetime()
                    else:
                        dt = datetime.fromisoformat(str(idx)[:19])
                except Exception:
                    dt = None

                action = str(row.get("Action", row.get("action", "")))
                firm = str(row.get("Firm", row.get("firm", "")))
                from_grade = str(row.get("FromGrade", row.get("fromGrade", "")))
                to_grade = str(row.get("ToGrade", row.get("toGrade", "")))

                date_str = str(idx)[:10] if idx is not None else None

                entry = UpgradeDowngrade(
                    date=date_str,
                    firm=firm,
                    action=action,
                    from_grade=from_grade,
                    to_grade=to_grade,
                )

                # Only include last 90 days in the list (limit to 20 entries)
                if dt and dt.replace(tzinfo=None) >= cutoff and len(upgrades_list) < 20:
                    upgrades_list.append(entry)

                    action_lower = action.lower()
                    if "upgrade" in action_lower or "initiated" in action_lower:
                        net_90d += 1
                    elif "downgrade" in action_lower:
                        net_90d -= 1

            return upgrades_list, net_90d if upgrades_list else None

        except Exception as e:
            logger.debug(f"Upgrades/downgrades fetch failed for {symbol}: {e}")
            return [], None

    def _fetch_recommendations_summary(self, ticker, symbol: str) -> Optional[dict]:
        """Fetch recommendation distribution (buy/hold/sell counts)."""
        try:
            recs = ticker.recommendations_summary
            if recs is None or recs.empty:
                return None

            # Use most recent period
            latest = recs.iloc[0] if len(recs) > 0 else None
            if latest is None:
                return None

            dist = {}
            for key in ["strongBuy", "buy", "hold", "sell", "strongSell"]:
                val = latest.get(key)
                if val is not None and val == val:
                    dist[key] = int(val)

            return dist if dist else None

        except Exception as e:
            logger.debug(f"Recommendations summary fetch failed for {symbol}: {e}")
            return None

    def _build_summary(
        self,
        eps_summary: Optional[str],
        beat_rate: Optional[float],
        avg_surprise: Optional[float],
        net_upgrades: Optional[int],
        recs_dist: Optional[dict],
    ) -> str:
        """Build LLM-ready analyst intelligence summary."""
        lines = []

        if eps_summary:
            lines.append(f"EPS Revisions: {eps_summary}")

        if beat_rate is not None:
            lines.append(f"Earnings Beat Rate: {beat_rate:.0f}%")
        if avg_surprise is not None:
            lines.append(f"Avg EPS Surprise: {avg_surprise:+.1f}%")

        if net_upgrades is not None:
            direction = "net upgrades" if net_upgrades > 0 else (
                "net downgrades" if net_upgrades < 0 else "balanced"
            )
            lines.append(f"Analyst Rating Changes (90d): {net_upgrades:+d} ({direction})")

        if recs_dist:
            total = sum(recs_dist.values())
            parts = []
            for key in ["strongBuy", "buy", "hold", "sell", "strongSell"]:
                if key in recs_dist:
                    parts.append(f"{key}: {recs_dist[key]}")
            lines.append(f"Consensus Distribution ({total} analysts): {', '.join(parts)}")

        return "\n".join(lines) if lines else "No analyst intelligence available"

    @staticmethod
    def _safe_float(val) -> Optional[float]:
        try:
            if val is None:
                return None
            f = float(val)
            return f if f == f else None
        except (ValueError, TypeError):
            return None
