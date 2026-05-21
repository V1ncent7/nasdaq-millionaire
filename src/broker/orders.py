"""Order Manager — orchestrates order lifecycle.

Validates requests, runs through pre-trade risk gate,
delegates to the broker, and persists every state transition.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from src.broker.base import (
    BrokerProvider, OrderRequest, OrderResult, OrderStatus,
)
from src.broker.risk_gate import PreTradeRiskGate, RiskDecision
from src.db.models import OrderRow
from src.db.repository import OrderRepository

logger = logging.getLogger(__name__)


class OrderManager:
    """Coordinates order creation through the full lifecycle.

    1. Validate request fields
    2. Pre-trade risk check via PreTradeRiskGate
    3. If requires_approval: persist as pending_approval, return
    4. Otherwise: submit to broker, persist result
    """

    def __init__(
        self,
        broker: BrokerProvider,
        risk_gate: PreTradeRiskGate,
        session: AsyncSession,
        *,
        require_approval: bool = True,
    ) -> None:
        self._broker = broker
        self._risk_gate = risk_gate
        self._session = session
        self._require_approval = require_approval

    async def place(self, request: OrderRequest) -> OrderResult:
        """Main entry point — validate, check risk, submit or queue."""
        self._validate(request)

        decision = await self._risk_gate.check(request)
        if decision.rejected:
            internal_id = str(uuid.uuid4())
            order_repo = OrderRepository(self._session)
            row = OrderRow(
                id=internal_id,
                symbol=request.symbol,
                side=request.side.value,
                order_type=request.order_type.value,
                quantity=request.quantity,
                limit_price=request.limit_price,
                stop_price=request.stop_price,
                status=OrderStatus.REJECTED.value,
                rejection_reason=decision.reason,
                source=request.source,
                analysis_id=request.analysis_id,
            )
            await order_repo.create(row)
            logger.warning("Order rejected by risk gate: %s", decision.reason)
            return OrderResult(
                internal_id=internal_id,
                status=OrderStatus.REJECTED,
                rejection_reason=decision.reason,
            )

        if self._require_approval and request.source == "signal_router":
            return await self._queue_for_approval(request)

        return await self._broker.submit_order(request)

    async def approve(self, order_id: str) -> OrderResult:
        """Approve a pending_approval order and submit to broker."""
        order_repo = OrderRepository(self._session)
        row = await order_repo.get(order_id)
        if row is None:
            return OrderResult(
                internal_id=order_id,
                status=OrderStatus.REJECTED,
                rejection_reason="Order not found",
            )
        if row.status != OrderStatus.PENDING_APPROVAL.value:
            return OrderResult(
                internal_id=order_id,
                status=OrderStatus(row.status),
                rejection_reason=f"Cannot approve order with status '{row.status}'",
            )
        request = OrderRequest(
            symbol=row.symbol,
            side=row.side,
            order_type=row.order_type,
            quantity=row.quantity,
            limit_price=row.limit_price,
            stop_price=row.stop_price,
            analysis_id=row.analysis_id,
            source=row.source,
        )
        result = await self._broker.submit_order(request)
        # Update the original row with broker result
        await order_repo.update_status(
            order_id,
            result.status.value,
            broker_order_id=result.broker_order_id,
            filled_quantity=result.filled_quantity,
            filled_avg_price=result.filled_avg_price,
            rejection_reason=result.rejection_reason,
        )
        return result

    async def reject(self, order_id: str, reason: str = "Manually rejected") -> OrderResult:
        """Reject a pending_approval order."""
        order_repo = OrderRepository(self._session)
        await order_repo.update_status(
            order_id, OrderStatus.REJECTED.value, rejection_reason=reason
        )
        return OrderResult(
            internal_id=order_id,
            status=OrderStatus.REJECTED,
            rejection_reason=reason,
        )

    async def cancel(self, order_id: str) -> OrderResult:
        """Cancel a submitted/partial order via the broker."""
        order_repo = OrderRepository(self._session)
        row = await order_repo.get(order_id)
        if row is None or row.broker_order_id is None:
            return OrderResult(
                internal_id=order_id,
                status=OrderStatus.REJECTED,
                rejection_reason="Order not found or not submitted",
            )
        result = await self._broker.cancel_order(row.broker_order_id)
        await order_repo.update_status(order_id, result.status.value)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _queue_for_approval(self, request: OrderRequest) -> OrderResult:
        internal_id = str(uuid.uuid4())
        order_repo = OrderRepository(self._session)
        row = OrderRow(
            id=internal_id,
            symbol=request.symbol,
            side=request.side.value,
            order_type=request.order_type.value,
            quantity=request.quantity,
            limit_price=request.limit_price,
            stop_price=request.stop_price,
            status=OrderStatus.PENDING_APPROVAL.value,
            source=request.source,
            analysis_id=request.analysis_id,
        )
        await order_repo.create(row)
        logger.info("Order %s queued for human approval: %s %s", internal_id[:8], request.side.value, request.symbol)
        return OrderResult(
            internal_id=internal_id,
            status=OrderStatus.PENDING_APPROVAL,
        )

    @staticmethod
    def _validate(request: OrderRequest) -> None:
        from src.broker.base import OrderType
        if request.order_type == OrderType.LIMIT and request.limit_price is None:
            raise ValueError("limit_price required for LIMIT orders")
        if request.order_type == OrderType.STOP_LOSS and request.stop_price is None:
            raise ValueError("stop_price required for STOP_LOSS orders")
        if request.order_type == OrderType.BRACKET and (
            request.stop_price is None
        ):
            raise ValueError("stop_price required for BRACKET orders")
