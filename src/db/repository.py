"""Repository pattern — all database CRUD operations.

Each repository takes an AsyncSession via dependency injection.
No global state; trivially testable with an in-memory SQLite session.
"""
from __future__ import annotations

from datetime import datetime, date, timedelta
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import (
    AlertRow, AnalysisHistoryRow, DailySnapshotRow,
    ExecutionRow, OrderRow, PositionRow,
)


class OrderRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def create(self, order: OrderRow) -> OrderRow:
        self._s.add(order)
        await self._s.flush()
        return order

    async def get(self, order_id: str) -> Optional[OrderRow]:
        result = await self._s.execute(select(OrderRow).where(OrderRow.id == order_id))
        return result.scalar_one_or_none()

    async def update_status(
        self,
        order_id: str,
        status: str,
        *,
        broker_order_id: str | None = None,
        filled_quantity: float | None = None,
        filled_avg_price: float | None = None,
        rejection_reason: str | None = None,
    ) -> None:
        values: dict = {"status": status, "updated_at": datetime.utcnow()}
        if broker_order_id is not None:
            values["broker_order_id"] = broker_order_id
        if filled_quantity is not None:
            values["filled_quantity"] = filled_quantity
        if filled_avg_price is not None:
            values["filled_avg_price"] = filled_avg_price
        if rejection_reason is not None:
            values["rejection_reason"] = rejection_reason
        await self._s.execute(
            update(OrderRow).where(OrderRow.id == order_id).values(**values)
        )

    async def list_by_status(self, status: str) -> list[OrderRow]:
        result = await self._s.execute(
            select(OrderRow).where(OrderRow.status == status).order_by(OrderRow.created_at.desc())
        )
        return list(result.scalars().all())

    async def list_by_symbol(self, symbol: str, limit: int = 50) -> list[OrderRow]:
        result = await self._s.execute(
            select(OrderRow)
            .where(OrderRow.symbol == symbol)
            .order_by(OrderRow.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def list_since(self, since: datetime, limit: int = 200) -> list[OrderRow]:
        result = await self._s.execute(
            select(OrderRow)
            .where(OrderRow.created_at >= since)
            .order_by(OrderRow.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def list_pending_approval_expired(self, ttl_minutes: int) -> list[OrderRow]:
        cutoff = datetime.utcnow() - timedelta(minutes=ttl_minutes)
        result = await self._s.execute(
            select(OrderRow)
            .where(OrderRow.status == "pending_approval")
            .where(OrderRow.created_at < cutoff)
        )
        return list(result.scalars().all())


class ExecutionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def create(self, execution: ExecutionRow) -> ExecutionRow:
        self._s.add(execution)
        await self._s.flush()
        return execution

    async def list_for_order(self, order_id: str) -> list[ExecutionRow]:
        result = await self._s.execute(
            select(ExecutionRow).where(ExecutionRow.order_id == order_id)
        )
        return list(result.scalars().all())


class PositionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def get(self, symbol: str) -> Optional[PositionRow]:
        result = await self._s.execute(
            select(PositionRow).where(PositionRow.symbol == symbol)
        )
        return result.scalar_one_or_none()

    async def list_all(self) -> list[PositionRow]:
        result = await self._s.execute(select(PositionRow))
        return list(result.scalars().all())

    async def upsert(self, position: PositionRow) -> PositionRow:
        existing = await self.get(position.symbol)
        if existing is None:
            self._s.add(position)
        else:
            existing.quantity = position.quantity
            existing.cost_basis = position.cost_basis
            existing.current_price = position.current_price
            existing.unrealized_pnl = position.unrealized_pnl
            existing.realized_pnl = position.realized_pnl
            existing.updated_at = datetime.utcnow()
        await self._s.flush()
        return existing or position

    async def delete(self, symbol: str) -> None:
        pos = await self.get(symbol)
        if pos is not None:
            await self._s.delete(pos)
            await self._s.flush()


class SnapshotRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def save(self, snapshot: DailySnapshotRow) -> DailySnapshotRow:
        self._s.add(snapshot)
        await self._s.flush()
        return snapshot

    async def get_by_date(self, d: date) -> Optional[DailySnapshotRow]:
        result = await self._s.execute(
            select(DailySnapshotRow).where(DailySnapshotRow.date == d)
        )
        return result.scalar_one_or_none()

    async def list_recent(self, days: int = 30) -> list[DailySnapshotRow]:
        since = date.today() - timedelta(days=days)
        result = await self._s.execute(
            select(DailySnapshotRow)
            .where(DailySnapshotRow.date >= since)
            .order_by(DailySnapshotRow.date.asc())
        )
        return list(result.scalars().all())

    async def get_peak_nav(self) -> float:
        result = await self._s.execute(select(DailySnapshotRow))
        rows = list(result.scalars().all())
        if not rows:
            return 0.0
        return max(r.nav for r in rows)


class AnalysisRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def save(self, row: AnalysisHistoryRow) -> AnalysisHistoryRow:
        self._s.add(row)
        await self._s.flush()
        return row

    async def get(self, analysis_id: str) -> Optional[AnalysisHistoryRow]:
        result = await self._s.execute(
            select(AnalysisHistoryRow).where(AnalysisHistoryRow.id == analysis_id)
        )
        return result.scalar_one_or_none()

    async def list_for_symbol(self, symbol: str, limit: int = 20) -> list[AnalysisHistoryRow]:
        result = await self._s.execute(
            select(AnalysisHistoryRow)
            .where(AnalysisHistoryRow.symbol == symbol)
            .order_by(AnalysisHistoryRow.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())


class AlertRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def create(self, alert: AlertRow) -> AlertRow:
        self._s.add(alert)
        await self._s.flush()
        return alert

    async def list_active(self) -> list[AlertRow]:
        result = await self._s.execute(
            select(AlertRow)
            .where(AlertRow.acknowledged == False)  # noqa: E712
            .order_by(AlertRow.created_at.desc())
        )
        return list(result.scalars().all())

    async def acknowledge(self, alert_id: str) -> None:
        await self._s.execute(
            update(AlertRow).where(AlertRow.id == alert_id).values(acknowledged=True)
        )
