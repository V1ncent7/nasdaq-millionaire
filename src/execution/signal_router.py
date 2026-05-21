"""Signal Router — bridge between analysis pipeline and order execution.

Consumes FinalRecommendation from the analysis pipeline.
Decides whether to create an order based on signal strength and config.
Persists the analysis to history for the feedback loop.
"""
from __future__ import annotations

import json
import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from src.broker.base import OrderRequest, OrderSide, OrderType
from src.broker.orders import OrderManager
from src.data.models import FinalRecommendation, Signal
from src.db.models import AnalysisHistoryRow
from src.db.repository import AnalysisRepository

logger = logging.getLogger(__name__)

# Signals that can trigger auto-execution
_AUTO_EXECUTE_SIGNALS = {Signal.STRONG_BUY, Signal.STRONG_SELL}
_EXECUTE_SIGNALS = {Signal.BUY, Signal.SELL, Signal.STRONG_BUY, Signal.STRONG_SELL}

# BUY signals suppressed this many trading days before an earnings announcement.
_EARNINGS_BLACKOUT_DAYS = 5


def check_earnings_blackout(
    signal: Signal,
    days_until_earnings: int | None,
    blackout_days: int = _EARNINGS_BLACKOUT_DAYS,
) -> tuple[bool, str]:
    """Return (allowed, reason) for an earnings blackout check.

    SELL/HOLD signals are always allowed — the blackout only protects new
    BUY entries from the binary gap risk of earnings announcements.
    """
    if signal not in {Signal.BUY, Signal.STRONG_BUY}:
        return True, "Non-buy signal — earnings blackout does not apply"

    if days_until_earnings is None:
        return True, "Earnings date unknown — blackout check skipped"

    if 0 < days_until_earnings <= blackout_days:
        return False, (
            f"EARNINGS BLACKOUT: reports in {days_until_earnings}d "
            f"(within {blackout_days}d window). BUY entry suppressed."
        )

    return True, f"OK — earnings in {days_until_earnings}d (outside {blackout_days}d window)"


class SignalRouter:
    """Routes FinalRecommendation to optional order creation.

    Config keys consumed (under trading.auto_execute):
      enabled           — master switch (default False)
      min_confidence    — minimum confidence to act (default 0.75)
      allowed_signals   — list of signal names to act on
      confirmation_required — require human approval (default True)
    """

    def __init__(
        self,
        order_manager: OrderManager,
        session: AsyncSession,
        config: dict,
    ) -> None:
        self._order_manager = order_manager
        self._session = session
        auto_cfg = config.get("trading", {}).get("auto_execute", {})
        self._enabled = auto_cfg.get("enabled", False)
        self._min_confidence = auto_cfg.get("min_confidence", 0.75)
        allowed = auto_cfg.get("allowed_signals", ["STRONG_BUY", "STRONG_SELL"])
        self._allowed_signals = {Signal(s) for s in allowed}

    async def route(
        self,
        recommendation: FinalRecommendation,
        portfolio_nav: float,
    ) -> str | None:
        """Process a recommendation. Returns order_id if order was created, else None."""
        analysis_id = await self._save_analysis(recommendation)

        if not self._enabled:
            logger.debug(
                "Auto-execute disabled — signal %s for %s not acted on",
                recommendation.signal.value, recommendation.symbol,
            )
            return None

        if recommendation.signal not in self._allowed_signals:
            logger.debug("Signal %s not in allowed_signals", recommendation.signal.value)
            return None

        if recommendation.confidence < self._min_confidence:
            logger.info(
                "Signal %s confidence %.2f below threshold %.2f — skipping",
                recommendation.signal.value, recommendation.confidence, self._min_confidence,
            )
            return None

        # Earnings blackout: suppress BUY entries within 5 trading days of earnings
        days_until = getattr(recommendation, "days_until_earnings", None)
        allowed, blackout_reason = check_earnings_blackout(recommendation.signal, days_until)
        if not allowed:
            logger.info(
                "Signal %s for %s blocked by earnings blackout: %s",
                recommendation.signal.value, recommendation.symbol, blackout_reason,
            )
            return None

        # Trend gate: suppress BUY entries when price is below SMA-200 in a downtrend
        if recommendation.signal in {Signal.BUY, Signal.STRONG_BUY}:
            qs = getattr(recommendation, "quant_scores_obj", None)
            if qs is not None and not qs.trend_gate_passes:
                logger.info(
                    "Signal %s for %s suppressed by trend gate: %s",
                    recommendation.signal.value, recommendation.symbol, qs.trend_gate_reason,
                )
                return None

        order_request = self._build_order(recommendation, portfolio_nav, analysis_id)
        if order_request is None:
            return None

        result = await self._order_manager.place(order_request)
        logger.info(
            "Signal router created order %s for %s %s (confidence=%.2f)",
            result.internal_id[:8], recommendation.signal.value,
            recommendation.symbol, recommendation.confidence,
        )
        return result.internal_id

    async def _save_analysis(self, rec: FinalRecommendation) -> str:
        analysis_id = str(uuid.uuid4())
        row = AnalysisHistoryRow(
            id=analysis_id,
            symbol=rec.symbol,
            signal=rec.signal.value,
            confidence=rec.confidence,
            price_at_signal=rec.current_price,
            quant_score=rec.quant_score,
            risk_level=rec.risk_assessment.risk_level if rec.risk_assessment else None,
            max_position_pct=rec.risk_assessment.max_position_pct if rec.risk_assessment else None,
            stop_loss_pct=rec.risk_assessment.stop_loss_pct if rec.risk_assessment else None,
            price_target=rec.price_target,
            recommendation_json=rec.model_dump_json(),
        )
        repo = AnalysisRepository(self._session)
        await repo.save(row)
        return analysis_id

    def _build_order(
        self,
        rec: FinalRecommendation,
        portfolio_nav: float,
        analysis_id: str,
    ) -> OrderRequest | None:
        side = OrderSide.BUY if rec.signal in {Signal.STRONG_BUY, Signal.BUY} else OrderSide.SELL

        # Position sizing from risk assessment
        max_pct = 5.0  # conservative default
        if rec.risk_assessment:
            max_pct = min(rec.risk_assessment.max_position_pct, 10.0)

        position_value = portfolio_nav * (max_pct / 100.0)
        if rec.current_price <= 0:
            logger.warning("Invalid price %.2f for %s — skipping order", rec.current_price, rec.symbol)
            return None

        quantity = round(position_value / rec.current_price, 4)
        if quantity <= 0:
            logger.warning("Computed quantity %.4f <= 0 for %s — skipping", quantity, rec.symbol)
            return None

        # Build bracket order if stop_loss_pct is available
        stop_price = None
        take_profit = None
        order_type = OrderType.MARKET

        if rec.risk_assessment and rec.risk_assessment.stop_loss_pct > 0:
            stop_pct = rec.risk_assessment.stop_loss_pct / 100.0
            if side == OrderSide.BUY:
                stop_price = round(rec.current_price * (1 - stop_pct), 4)
                if rec.price_target:
                    take_profit = rec.price_target
            else:
                stop_price = round(rec.current_price * (1 + stop_pct), 4)
            order_type = OrderType.BRACKET if stop_price else OrderType.MARKET

        return OrderRequest(
            symbol=rec.symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            stop_price=stop_price,
            take_profit_price=take_profit,
            analysis_id=analysis_id,
            source="signal_router",
        )
