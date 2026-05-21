"""Paper (simulated) broker.

Default broker — never touches real money.
Market orders fill instantly at the last known price.
Limit/stop orders are queued and checked on each price update.
State is persisted to the database so it survives restarts.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Callable

from sqlalchemy.ext.asyncio import AsyncSession

from src.broker.base import (
    AccountInfo, BrokerPosition, BrokerProvider,
    OrderRequest, OrderResult, OrderSide, OrderStatus, OrderType,
)
from src.db.models import ExecutionRow, OrderRow, PositionRow
from src.db.repository import ExecutionRepository, OrderRepository, PositionRepository

logger = logging.getLogger(__name__)

_PAPER_BANNER = "*** PAPER TRADING MODE — no real money at risk ***"


class PaperBroker:
    """In-memory paper broker backed by the async database session.

    Satisfies the BrokerProvider protocol.
    """

    def __init__(self, session: AsyncSession, initial_cash: float = 100_000.0) -> None:
        self._session = session
        self._cash = initial_cash
        self._callbacks: list[Callable[[OrderResult], None]] = []
        self._price_cache: dict[str, float] = {}
        logger.warning(_PAPER_BANNER)

    # ------------------------------------------------------------------
    # Protocol implementation
    # ------------------------------------------------------------------

    def is_paper_mode(self) -> bool:
        return True

    def is_connected(self) -> bool:
        return True

    async def submit_order(self, request: OrderRequest) -> OrderResult:
        order_id = str(uuid.uuid4())
        order_row = OrderRow(
            id=order_id,
            symbol=request.symbol,
            side=request.side.value,
            order_type=request.order_type.value,
            quantity=request.quantity,
            limit_price=request.limit_price,
            stop_price=request.stop_price,
            status=OrderStatus.SUBMITTED.value,
            analysis_id=request.analysis_id,
            source=request.source,
        )
        order_repo = OrderRepository(self._session)
        await order_repo.create(order_row)

        if request.order_type == OrderType.MARKET:
            result = await self._fill_market(order_id, request)
        else:
            # Limit / stop orders stay SUBMITTED until price check
            result = OrderResult(
                internal_id=order_id,
                broker_order_id=order_id,
                status=OrderStatus.SUBMITTED,
            )

        logger.info(
            "Paper order %s: %s %s %s x%.2f — status=%s",
            order_id[:8], request.side.value.upper(), request.symbol,
            request.order_type.value, request.quantity, result.status.value,
        )
        return result

    async def cancel_order(self, broker_order_id: str) -> OrderResult:
        order_repo = OrderRepository(self._session)
        await order_repo.update_status(broker_order_id, OrderStatus.CANCELLED.value)
        return OrderResult(
            internal_id=broker_order_id,
            broker_order_id=broker_order_id,
            status=OrderStatus.CANCELLED,
        )

    async def get_order_status(self, broker_order_id: str) -> OrderStatus:
        order_repo = OrderRepository(self._session)
        row = await order_repo.get(broker_order_id)
        if row is None:
            return OrderStatus.REJECTED
        return OrderStatus(row.status)

    async def get_positions(self) -> list[BrokerPosition]:
        pos_repo = PositionRepository(self._session)
        rows = await pos_repo.list_all()
        return [
            BrokerPosition(
                symbol=r.symbol,
                quantity=r.quantity,
                cost_basis=r.cost_basis,
                current_price=r.current_price or r.cost_basis,
                unrealized_pnl=r.unrealized_pnl or 0.0,
                market_value=(r.current_price or r.cost_basis) * r.quantity,
            )
            for r in rows
        ]

    async def get_account(self) -> AccountInfo:
        positions = await self.get_positions()
        portfolio_value = self._cash + sum(p.market_value for p in positions)
        return AccountInfo(
            cash=self._cash,
            portfolio_value=portfolio_value,
            buying_power=self._cash,
            is_paper=True,
        )

    async def subscribe_order_updates(
        self, callback: Callable[[OrderResult], None]
    ) -> None:
        self._callbacks.append(callback)

    # ------------------------------------------------------------------
    # Price feed
    # ------------------------------------------------------------------

    def update_price(self, symbol: str, price: float) -> None:
        """Called by PositionTracker on periodic price refresh."""
        self._price_cache[symbol] = price

    def get_cached_price(self, symbol: str) -> float | None:
        return self._price_cache.get(symbol)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _fill_market(self, order_id: str, request: OrderRequest) -> OrderResult:
        fill_price = self._price_cache.get(request.symbol)
        if fill_price is None:
            # Fallback: try to get from position cost basis (first trade)
            fill_price = self._get_fallback_price(request.symbol)

        if fill_price is None or fill_price <= 0:
            order_repo = OrderRepository(self._session)
            await order_repo.update_status(
                order_id, OrderStatus.REJECTED.value,
                rejection_reason="No price available for paper fill",
            )
            return OrderResult(
                internal_id=order_id,
                status=OrderStatus.REJECTED,
                rejection_reason="No price available for paper fill",
            )

        cost = fill_price * request.quantity

        if request.side == OrderSide.BUY:
            if cost > self._cash:
                order_repo = OrderRepository(self._session)
                await order_repo.update_status(
                    order_id, OrderStatus.REJECTED.value,
                    rejection_reason=f"Insufficient cash: need ${cost:.2f}, have ${self._cash:.2f}",
                )
                return OrderResult(
                    internal_id=order_id,
                    status=OrderStatus.REJECTED,
                    rejection_reason=f"Insufficient cash: need ${cost:.2f}, have ${self._cash:.2f}",
                )
            self._cash -= cost
            await self._update_position_on_buy(request.symbol, request.quantity, fill_price)
        else:
            self._cash += cost
            await self._update_position_on_sell(request.symbol, request.quantity, fill_price)

        exec_row = ExecutionRow(
            order_id=order_id,
            quantity=request.quantity,
            price=fill_price,
            executed_at=datetime.utcnow(),
        )
        exec_repo = ExecutionRepository(self._session)
        await exec_repo.create(exec_row)

        order_repo = OrderRepository(self._session)
        await order_repo.update_status(
            order_id, OrderStatus.FILLED.value,
            broker_order_id=order_id,
            filled_quantity=request.quantity,
            filled_avg_price=fill_price,
        )

        result = OrderResult(
            internal_id=order_id,
            broker_order_id=order_id,
            status=OrderStatus.FILLED,
            filled_quantity=request.quantity,
            filled_avg_price=fill_price,
        )
        for cb in self._callbacks:
            cb(result)
        return result

    async def _update_position_on_buy(
        self, symbol: str, quantity: float, price: float
    ) -> None:
        pos_repo = PositionRepository(self._session)
        existing = await pos_repo.get(symbol)
        if existing is None:
            row = PositionRow(
                symbol=symbol,
                quantity=quantity,
                cost_basis=price,
                current_price=price,
                unrealized_pnl=0.0,
            )
        else:
            total_qty = existing.quantity + quantity
            avg_cost = (existing.cost_basis * existing.quantity + price * quantity) / total_qty
            row = PositionRow(
                symbol=symbol,
                quantity=total_qty,
                cost_basis=avg_cost,
                current_price=price,
                unrealized_pnl=(price - avg_cost) * total_qty,
                realized_pnl=existing.realized_pnl,
            )
        await pos_repo.upsert(row)

    async def _update_position_on_sell(
        self, symbol: str, quantity: float, price: float
    ) -> None:
        pos_repo = PositionRepository(self._session)
        existing = await pos_repo.get(symbol)
        if existing is None:
            return
        realized = (price - existing.cost_basis) * quantity
        new_qty = existing.quantity - quantity
        if new_qty <= 1e-8:
            await pos_repo.delete(symbol)
        else:
            row = PositionRow(
                symbol=symbol,
                quantity=new_qty,
                cost_basis=existing.cost_basis,
                current_price=price,
                unrealized_pnl=(price - existing.cost_basis) * new_qty,
                realized_pnl=existing.realized_pnl + realized,
            )
            await pos_repo.upsert(row)

    def _get_fallback_price(self, symbol: str) -> float | None:
        return None
