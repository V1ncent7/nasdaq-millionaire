"""Tests for PaperBroker — order submission, fills, position updates."""
from __future__ import annotations

import pytest
import pytest_asyncio

from src.broker.base import OrderRequest, OrderSide, OrderStatus, OrderType
from src.broker.paper import PaperBroker


@pytest_asyncio.fixture
async def broker(db_session):
    b = PaperBroker(db_session, initial_cash=10_000.0)
    return b


@pytest.mark.asyncio
async def test_is_paper_mode(broker):
    assert broker.is_paper_mode() is True


@pytest.mark.asyncio
async def test_is_connected(broker):
    assert broker.is_connected() is True


@pytest.mark.asyncio
async def test_market_order_rejected_no_price(broker):
    request = OrderRequest(
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=10,
    )
    result = await broker.submit_order(request)
    assert result.status == OrderStatus.REJECTED
    assert "No price available" in result.rejection_reason


@pytest.mark.asyncio
async def test_market_buy_fills_when_price_available(broker):
    broker.update_price("AAPL", 150.0)
    request = OrderRequest(
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=10,
    )
    result = await broker.submit_order(request)
    assert result.status == OrderStatus.FILLED
    assert result.filled_quantity == 10
    assert result.filled_avg_price == 150.0


@pytest.mark.asyncio
async def test_buy_reduces_cash(broker):
    broker.update_price("AAPL", 100.0)
    request = OrderRequest(
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=10,
    )
    await broker.submit_order(request)
    account = await broker.get_account()
    assert account.cash == pytest.approx(10_000.0 - 1_000.0)


@pytest.mark.asyncio
async def test_buy_rejected_insufficient_cash(broker):
    broker.update_price("AAPL", 200.0)
    request = OrderRequest(
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=100,  # 100 * 200 = 20000 > 10000
    )
    result = await broker.submit_order(request)
    assert result.status == OrderStatus.REJECTED
    assert "Insufficient cash" in result.rejection_reason


@pytest.mark.asyncio
async def test_position_created_after_buy(broker):
    broker.update_price("TSLA", 250.0)
    await broker.submit_order(OrderRequest(
        symbol="TSLA", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity=4,
    ))
    positions = await broker.get_positions()
    assert len(positions) == 1
    assert positions[0].symbol == "TSLA"
    assert positions[0].quantity == 4
    assert positions[0].cost_basis == 250.0


@pytest.mark.asyncio
async def test_sell_closes_position(broker):
    broker.update_price("MSFT", 300.0)
    await broker.submit_order(OrderRequest(
        symbol="MSFT", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity=5,
    ))
    result = await broker.submit_order(OrderRequest(
        symbol="MSFT", side=OrderSide.SELL,
        order_type=OrderType.MARKET, quantity=5,
    ))
    assert result.status == OrderStatus.FILLED
    positions = await broker.get_positions()
    assert len(positions) == 0


@pytest.mark.asyncio
async def test_limit_order_stays_submitted(broker):
    broker.update_price("NVDA", 500.0)
    request = OrderRequest(
        symbol="NVDA",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=2,
        limit_price=490.0,
    )
    result = await broker.submit_order(request)
    assert result.status == OrderStatus.SUBMITTED


@pytest.mark.asyncio
async def test_cancel_order(broker):
    broker.update_price("AAPL", 150.0)
    req = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.LIMIT, quantity=1, limit_price=140.0,
    )
    result = await broker.submit_order(req)
    cancel = await broker.cancel_order(result.broker_order_id)
    assert cancel.status == OrderStatus.CANCELLED


@pytest.mark.asyncio
async def test_fill_callback_called(broker):
    broker.update_price("AAPL", 150.0)
    received = []
    await broker.subscribe_order_updates(received.append)
    await broker.submit_order(OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity=1,
    ))
    assert len(received) == 1
    assert received[0].status == OrderStatus.FILLED
