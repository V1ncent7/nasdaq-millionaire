"""Confirmation Gate — manages human-in-the-loop approval flow.

Scans for expired pending_approval orders and cancels them.
Meant to be called periodically (e.g., every 5 minutes via APScheduler).
"""
from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from src.broker.orders import OrderManager
from src.db.repository import OrderRepository

logger = logging.getLogger(__name__)


class ConfirmationGate:
    """Handles TTL expiry of pending_approval orders."""

    def __init__(
        self,
        order_manager: OrderManager,
        session: AsyncSession,
        ttl_minutes: int = 30,
    ) -> None:
        self._order_manager = order_manager
        self._session = session
        self._ttl_minutes = ttl_minutes

    async def expire_stale_orders(self) -> int:
        """Cancel all pending_approval orders older than TTL. Returns count cancelled."""
        repo = OrderRepository(self._session)
        stale = await repo.list_pending_approval_expired(self._ttl_minutes)
        count = 0
        for order in stale:
            await self._order_manager.reject(
                order.id,
                reason=f"Auto-expired after {self._ttl_minutes} minutes without approval",
            )
            logger.info("Auto-expired order %s for %s", order.id[:8], order.symbol)
            count += 1
        if count:
            logger.warning("Expired %d stale pending_approval orders", count)
        return count
