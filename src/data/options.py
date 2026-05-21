"""Options market data fetcher — put/call ratios, implied volatility, max pain.

Uses yfinance's options and option_chain APIs to extract market sentiment
signals from the options market.
"""

import logging
import math
from typing import Optional

import numpy as np
import yfinance as yf

from .models import OptionsSnapshot

logger = logging.getLogger(__name__)


class OptionsDataFetcher:
    """Fetches and analyzes options market data for sentiment signals."""

    def fetch(self, symbol: str) -> OptionsSnapshot:
        """Fetch options snapshot for a symbol.

        Processes the nearest 1-2 expiry dates for efficiency.
        Returns put/call ratios, IV metrics, max pain, and unusual activity.
        """
        ticker = yf.Ticker(symbol)

        try:
            expiry_dates = ticker.options
            if not expiry_dates:
                return OptionsSnapshot(
                    symbol=symbol,
                    formatted_summary="No options data available",
                )
        except Exception as e:
            logger.warning(f"Options expiry dates fetch failed for {symbol}: {e}")
            return OptionsSnapshot(
                symbol=symbol,
                formatted_summary="No options data available",
            )

        # Process nearest 1-2 expiries
        expiries_to_process = expiry_dates[:2]

        total_call_oi = 0
        total_put_oi = 0
        total_call_vol = 0
        total_put_vol = 0
        atm_iv = None
        unusual_activity = []
        max_pain = None

        try:
            current_price = ticker.fast_info.get("lastPrice") or ticker.info.get("currentPrice")
        except Exception:
            current_price = None

        for expiry in expiries_to_process:
            try:
                chain = ticker.option_chain(expiry)
                calls = chain.calls
                puts = chain.puts

                if calls is None or puts is None:
                    continue

                # Aggregate OI and volume
                call_oi = int(calls["openInterest"].sum()) if "openInterest" in calls.columns else 0
                put_oi = int(puts["openInterest"].sum()) if "openInterest" in puts.columns else 0
                call_vol = int(calls["volume"].fillna(0).sum()) if "volume" in calls.columns else 0
                put_vol = int(puts["volume"].fillna(0).sum()) if "volume" in puts.columns else 0

                total_call_oi += call_oi
                total_put_oi += put_oi
                total_call_vol += call_vol
                total_put_vol += put_vol

                # ATM IV (from nearest expiry only, nearest strike to current price)
                if atm_iv is None and current_price:
                    atm_iv = self._get_atm_iv(calls, puts, current_price)

                # Max pain (nearest expiry only)
                if max_pain is None:
                    max_pain = self._compute_max_pain(calls, puts)

                # Unusual activity detection (nearest expiry)
                if len(unusual_activity) < 5:
                    unusual_activity.extend(
                        self._detect_unusual_activity(calls, puts, current_price, expiry)
                    )

            except Exception as e:
                logger.debug(f"Option chain fetch failed for {symbol} {expiry}: {e}")
                continue

        # Compute ratios
        pc_ratio_oi = round(total_put_oi / total_call_oi, 3) if total_call_oi > 0 else None
        pc_ratio_vol = round(total_put_vol / total_call_vol, 3) if total_call_vol > 0 else None

        # IV percentile proxy: compare ATM IV to 30-day historical volatility
        iv_pct_proxy = None
        if atm_iv and current_price:
            iv_pct_proxy = self._compute_iv_percentile_proxy(ticker, atm_iv, symbol)

        formatted = self._build_summary(
            pc_ratio_oi, pc_ratio_vol, atm_iv, iv_pct_proxy,
            max_pain, unusual_activity, current_price,
        )

        return OptionsSnapshot(
            symbol=symbol,
            put_call_ratio_oi=pc_ratio_oi,
            put_call_ratio_volume=pc_ratio_vol,
            atm_iv=atm_iv,
            iv_percentile_proxy=iv_pct_proxy,
            max_pain=max_pain,
            unusual_activity=unusual_activity[:5],
            formatted_summary=formatted,
        )

    def _get_atm_iv(self, calls, puts, current_price: float) -> Optional[float]:
        """Get ATM implied volatility from nearest strike."""
        try:
            # Find nearest call strike
            if "strike" not in calls.columns or "impliedVolatility" not in calls.columns:
                return None

            calls_valid = calls[calls["impliedVolatility"] > 0].copy()
            puts_valid = puts[puts["impliedVolatility"] > 0].copy()

            if calls_valid.empty and puts_valid.empty:
                return None

            atm_ivs = []
            if not calls_valid.empty:
                calls_valid["dist"] = abs(calls_valid["strike"] - current_price)
                nearest_call_iv = float(calls_valid.loc[calls_valid["dist"].idxmin(), "impliedVolatility"])
                atm_ivs.append(nearest_call_iv)

            if not puts_valid.empty:
                puts_valid["dist"] = abs(puts_valid["strike"] - current_price)
                nearest_put_iv = float(puts_valid.loc[puts_valid["dist"].idxmin(), "impliedVolatility"])
                atm_ivs.append(nearest_put_iv)

            return round(sum(atm_ivs) / len(atm_ivs) * 100, 2) if atm_ivs else None

        except Exception:
            return None

    def _compute_max_pain(self, calls, puts) -> Optional[float]:
        """Compute max pain price (strike where total option holder losses are maximized)."""
        try:
            if "strike" not in calls.columns or "openInterest" not in calls.columns:
                return None

            strikes = sorted(set(calls["strike"].tolist()) | set(puts["strike"].tolist()))
            if not strikes:
                return None

            # Build OI lookup
            call_oi = dict(zip(calls["strike"], calls["openInterest"].fillna(0)))
            put_oi = dict(zip(puts["strike"], puts["openInterest"].fillna(0)))

            min_pain = float("inf")
            max_pain_strike = None

            for test_price in strikes:
                total_pain = 0.0
                # Call holder pain: max(0, strike - test_price) * OI (calls expire worthless below strike)
                # Actually: call holders lose when price < strike
                for strike, oi in call_oi.items():
                    if test_price > strike:
                        total_pain += 0  # calls are ITM, no loss for holder
                    else:
                        total_pain += (strike - test_price) * oi  # actually this is writer's perspective

                # Simplify: use standard max pain calculation
                # Total pain at test_price = sum of call_loss + put_loss for writers
                total_pain = 0.0
                for strike, oi in call_oi.items():
                    if test_price > strike:
                        total_pain += (test_price - strike) * oi
                for strike, oi in put_oi.items():
                    if test_price < strike:
                        total_pain += (strike - test_price) * oi

                if total_pain < min_pain:
                    min_pain = total_pain
                    max_pain_strike = test_price

            return round(max_pain_strike, 2) if max_pain_strike else None

        except Exception:
            return None

    def _detect_unusual_activity(
        self, calls, puts, current_price: Optional[float], expiry: str,
    ) -> list[str]:
        """Detect unusual options activity (volume >> open interest)."""
        unusual = []

        for label, df in [("CALL", calls), ("PUT", puts)]:
            try:
                if "volume" not in df.columns or "openInterest" not in df.columns:
                    continue

                for _, row in df.iterrows():
                    vol = row.get("volume", 0) or 0
                    oi = row.get("openInterest", 0) or 0
                    strike = row.get("strike", 0)

                    # Flag if volume > 5x OI and absolute volume is meaningful
                    if oi > 0 and vol > 5 * oi and vol >= 100:
                        otm_label = ""
                        if current_price and strike:
                            if label == "CALL" and strike > current_price * 1.05:
                                otm_label = " (OTM)"
                            elif label == "PUT" and strike < current_price * 0.95:
                                otm_label = " (OTM)"

                        unusual.append(
                            f"{label} ${strike:.0f} exp {expiry}: vol={vol:,} vs OI={oi:,} "
                            f"({vol / oi:.0f}x){otm_label}"
                        )

                    if len(unusual) >= 5:
                        break

            except Exception:
                continue

        return unusual

    def _compute_iv_percentile_proxy(
        self, ticker, atm_iv: float, symbol: str,
    ) -> Optional[float]:
        """Compare current IV to 30-day historical volatility as a proxy for IV rank."""
        try:
            hist = ticker.history(period="2mo")
            if hist is None or len(hist) < 20:
                return None

            # 30-day historical volatility (annualized)
            returns = hist["Close"].pct_change().dropna()
            if len(returns) < 20:
                return None

            hv_30 = float(returns.tail(30).std() * math.sqrt(252) * 100)

            if hv_30 <= 0:
                return None

            # IV / HV ratio: >1 means IV is elevated vs realized vol
            return round(atm_iv / hv_30, 2)

        except Exception:
            return None

    def _build_summary(
        self,
        pc_oi: Optional[float],
        pc_vol: Optional[float],
        atm_iv: Optional[float],
        iv_pct: Optional[float],
        max_pain: Optional[float],
        unusual: list[str],
        current_price: Optional[float],
    ) -> str:
        """Build LLM-ready options sentiment summary."""
        lines = []

        if pc_oi is not None:
            sentiment = "bearish" if pc_oi > 1.2 else ("bullish" if pc_oi < 0.7 else "neutral")
            lines.append(f"Put/Call Ratio (OI): {pc_oi:.2f} ({sentiment})")
        if pc_vol is not None:
            lines.append(f"Put/Call Ratio (Volume): {pc_vol:.2f}")

        if atm_iv is not None:
            lines.append(f"ATM Implied Volatility: {atm_iv:.1f}%")
        if iv_pct is not None:
            elevated = "elevated" if iv_pct > 1.3 else ("low" if iv_pct < 0.7 else "normal")
            lines.append(f"IV/HV Ratio: {iv_pct:.2f} ({elevated} vs historical)")

        if max_pain is not None:
            lines.append(f"Max Pain: ${max_pain:.2f}")
            if current_price:
                diff_pct = (max_pain - current_price) / current_price * 100
                lines.append(f"  Price vs Max Pain: {diff_pct:+.1f}%")

        if unusual:
            lines.append(f"\nUnusual Options Activity ({len(unusual)} signals):")
            for u in unusual[:5]:
                lines.append(f"  - {u}")

        return "\n".join(lines) if lines else "No options data available"
