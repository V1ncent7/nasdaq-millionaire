"""Tests for database repositories using in-memory SQLite."""
from __future__ import annotations

from datetime import datetime

import pytest

from src.db.models import AlertRow, AnalysisHistoryRow, OrderRow, PositionRow
from src.db.repository import (
    AlertRepository, AnalysisRepository, OrderRepository,
    PositionRepository, SnapshotRepository,
)


@pytest.mark.asyncio
async def test_order_create_and_get(db_session):
    repo = OrderRepository(db_session)
    row = OrderRow(
        id="test-id-1",
        symbol="AAPL",
        side="buy",
        order_type="market",
        quantity=10.0,
        status="submitted",
    )
    await repo.create(row)
    fetched = await repo.get("test-id-1")
    assert fetched is not None
    assert fetched.symbol == "AAPL"
    assert fetched.quantity == 10.0


@pytest.mark.asyncio
async def test_order_update_status(db_session):
    repo = OrderRepository(db_session)
    row = OrderRow(id="test-id-2", symbol="MSFT", side="buy",
                   order_type="market", quantity=5.0, status="submitted")
    await repo.create(row)
    await repo.update_status("test-id-2", "filled", filled_quantity=5.0, filled_avg_price=300.0)
    fetched = await repo.get("test-id-2")
    assert fetched.status == "filled"
    assert fetched.filled_quantity == 5.0
    assert fetched.filled_avg_price == 300.0


@pytest.mark.asyncio
async def test_order_list_by_status(db_session):
    repo = OrderRepository(db_session)
    for i, status in enumerate(["pending_approval", "pending_approval", "filled"]):
        await repo.create(OrderRow(
            id=f"list-test-{i}", symbol="NVDA", side="buy",
            order_type="market", quantity=1.0, status=status,
        ))
    pending = await repo.list_by_status("pending_approval")
    assert len(pending) == 2


@pytest.mark.asyncio
async def test_position_upsert_and_get(db_session):
    repo = PositionRepository(db_session)
    pos = PositionRow(symbol="TSLA", quantity=10.0, cost_basis=200.0,
                      current_price=210.0, unrealized_pnl=100.0)
    await repo.upsert(pos)
    fetched = await repo.get("TSLA")
    assert fetched is not None
    assert fetched.cost_basis == 200.0

    # Upsert again with updated price
    updated = PositionRow(symbol="TSLA", quantity=10.0, cost_basis=200.0,
                          current_price=220.0, unrealized_pnl=200.0)
    await repo.upsert(updated)
    fetched2 = await repo.get("TSLA")
    assert fetched2.current_price == 220.0


@pytest.mark.asyncio
async def test_position_delete(db_session):
    repo = PositionRepository(db_session)
    await repo.upsert(PositionRow(symbol="AMZN", quantity=2.0, cost_basis=180.0))
    await repo.delete("AMZN")
    assert await repo.get("AMZN") is None


@pytest.mark.asyncio
async def test_alert_create_and_acknowledge(db_session):
    repo = AlertRepository(db_session)
    alert = AlertRow(
        id="alert-1",
        alert_type="daily_loss",
        severity="warning",
        message="Daily loss exceeded 2%",
    )
    await repo.create(alert)
    active = await repo.list_active()
    assert len(active) == 1

    await repo.acknowledge("alert-1")
    active_after = await repo.list_active()
    assert len(active_after) == 0


@pytest.mark.asyncio
async def test_analysis_save_and_retrieve(db_session):
    repo = AnalysisRepository(db_session)
    row = AnalysisHistoryRow(
        id="analysis-1",
        symbol="GOOGL",
        signal="STRONG_BUY",
        confidence=0.85,
        price_at_signal=175.0,
        quant_score=72.0,
    )
    await repo.save(row)
    fetched = await repo.get("analysis-1")
    assert fetched is not None
    assert fetched.signal == "STRONG_BUY"
    assert fetched.confidence == 0.85
