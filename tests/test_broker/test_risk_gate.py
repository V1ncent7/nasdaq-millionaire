"""Tests for PreTradeRiskGate — pure logic, no broker calls for most cases."""
from __future__ import annotations

import pytest
import pytest_asyncio

from src.broker.base import OrderRequest, OrderSide, OrderType
from src.broker.paper import PaperBroker
from src.broker.risk_gate import PreTradeRiskGate


@pytest_asyncio.fixture
async def paper_broker(db_session):
    return PaperBroker(db_session, initial_cash=100_000.0)


@pytest_asyncio.fixture
async def risk_gate(paper_broker, base_config):
    return PreTradeRiskGate(paper_broker, base_config)


@pytest.mark.asyncio
async def test_paper_mode_always_approved(paper_broker, base_config):
    gate = PreTradeRiskGate(paper_broker, base_config)
    paper_broker.update_price("AAPL", 100.0)
    req = OrderRequest(symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1)
    decision = await gate.check(req)
    assert not decision.rejected


@pytest.mark.asyncio
async def test_live_mode_rejected_without_acknowledgement(db_session):
    broker = PaperBroker(db_session, initial_cash=100_000.0)

    class FakeLiveBroker:
        def is_paper_mode(self): return False
        def is_connected(self): return True
        async def get_account(self): ...

    config = {
        "trading": {"mode": "live", "live": {"acknowledged": False}},
        "risk_limits": {},
    }
    gate = PreTradeRiskGate(FakeLiveBroker(), config)
    req = OrderRequest(symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1)
    decision = await gate.check(req)
    assert decision.rejected
    assert "not acknowledged" in decision.reason


@pytest.mark.asyncio
async def test_position_size_limit_enforced(paper_broker, base_config):
    # NAV = 100k cash, max_position_pct = 10% = 10k
    # Order: 200 shares @ 100 = 20k > 10k limit
    paper_broker.update_price("AAPL", 100.0)
    gate = PreTradeRiskGate(paper_broker, base_config)
    req = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.LIMIT, quantity=200, limit_price=100.0,
    )
    decision = await gate.check(req)
    assert decision.rejected
    assert "max position limit" in decision.reason


@pytest.mark.asyncio
async def test_position_within_limit_approved(paper_broker, base_config):
    paper_broker.update_price("AAPL", 100.0)
    gate = PreTradeRiskGate(paper_broker, base_config)
    # 50 shares @ 100 = 5k = 5% of 100k NAV (within 10% limit)
    req = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.LIMIT, quantity=50, limit_price=100.0,
    )
    decision = await gate.check(req)
    assert not decision.rejected


@pytest.mark.asyncio
async def test_sell_always_approved(paper_broker, base_config):
    """Closing positions should never be blocked by risk gate."""
    gate = PreTradeRiskGate(paper_broker, base_config)
    req = OrderRequest(
        symbol="AAPL", side=OrderSide.SELL,
        order_type=OrderType.MARKET, quantity=1000,
    )
    decision = await gate.check(req)
    assert not decision.rejected


@pytest.mark.asyncio
async def test_drawdown_circuit_breaker(paper_broker, base_config):
    """BUY orders should be blocked when drawdown exceeds limit."""
    # Simulate: peak NAV was $120k, current NAV is $100k → 16.7% drawdown
    # max_drawdown_pct default is 5%
    gate = PreTradeRiskGate(paper_broker, base_config, peak_nav=120_000.0)
    paper_broker.update_price("AAPL", 100.0)
    req = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity=1,
    )
    decision = await gate.check(req)
    assert decision.rejected
    assert "CIRCUIT BREAKER" in decision.reason


@pytest.mark.asyncio
async def test_drawdown_within_limit_approved(paper_broker, base_config):
    """BUY orders should be approved when drawdown is within limit."""
    # Peak NAV = $101k, current NAV = $100k → 1% drawdown (under 5% limit)
    gate = PreTradeRiskGate(paper_broker, base_config, peak_nav=101_000.0)
    paper_broker.update_price("AAPL", 100.0)
    req = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.LIMIT, quantity=5, limit_price=100.0,
    )
    decision = await gate.check(req)
    assert not decision.rejected


@pytest.mark.asyncio
async def test_daily_order_limit(paper_broker, base_config):
    """Orders should be blocked after hitting daily order limit."""
    config = {**base_config, "risk_limits": {"max_daily_orders": 2, "max_position_pct": 50}}
    gate = PreTradeRiskGate(paper_broker, config)
    paper_broker.update_price("AAPL", 100.0)
    req = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.LIMIT, quantity=1, limit_price=100.0,
    )
    # First two should pass
    d1 = await gate.check(req)
    assert not d1.rejected
    d2 = await gate.check(req)
    assert not d2.rejected
    # Third should be blocked
    d3 = await gate.check(req)
    assert d3.rejected
    assert "Daily order limit" in d3.reason


@pytest.mark.asyncio
async def test_market_order_without_price_rejected(paper_broker, base_config):
    """MARKET order without limit_price AND no broker-cached price must be
    rejected — previously this silently bypassed the position-size cap
    because order_value evaluated to zero.
    """
    # Deliberately DO NOT call paper_broker.update_price() so the broker has
    # no cached price for this symbol.
    gate = PreTradeRiskGate(paper_broker, base_config)
    req = OrderRequest(
        symbol="XXXUNKNOWN", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity=10_000,   # absurd quantity
    )
    decision = await gate.check(req)
    assert decision.rejected
    assert "position size" in decision.reason.lower() or "reference price" in decision.reason.lower()


@pytest.mark.asyncio
async def test_market_order_uses_broker_cached_price(paper_broker, base_config):
    """MARKET order with no limit_price falls back to broker's cached price
    and enforces the position-size cap correctly.
    """
    paper_broker.update_price("AAPL", 100.0)
    gate = PreTradeRiskGate(paper_broker, base_config)
    # max_position_pct default 10 on 100k NAV → 10k cap. 200 × 100 = 20k → reject.
    big = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity=200,
    )
    big_decision = await gate.check(big)
    assert big_decision.rejected
    assert "max position limit" in big_decision.reason
    # 50 × 100 = 5k → within limit.
    small = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity=50,
    )
    small_decision = await gate.check(small)
    assert not small_decision.rejected


@pytest.mark.asyncio
async def test_live_with_acknowledged_passes_gate():
    """Live broker + explicit acknowledgement must clear the live-mode gate.

    This is the "safety lock OFF" scenario and must continue to work as
    documented — otherwise there's no way to ever enable live trading.
    """
    class FakeLiveBroker:
        def is_paper_mode(self): return False
        def is_connected(self): return True
        async def get_account(self):
            from src.broker.base import AccountInfo
            return AccountInfo(
                cash=100_000.0, portfolio_value=100_000.0,
                buying_power=100_000.0, is_paper=False,
            )
    config = {
        "trading": {"mode": "live", "live": {"acknowledged": True}},
        "risk_limits": {"max_position_pct": 10.0, "max_daily_orders": 20},
    }
    gate = PreTradeRiskGate(FakeLiveBroker(), config)
    # Use explicit limit_price so position-size check has a reference.
    req = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.LIMIT, quantity=50, limit_price=100.0,
    )
    decision = await gate.check(req)
    assert not decision.rejected, (
        f"Live + acknowledged should pass but got: {decision.reason}"
    )


@pytest.mark.asyncio
async def test_live_without_mode_still_rejected():
    """Even with acknowledged=true, if trading.mode is not 'live' the live
    path shouldn't open. Prevents a misleading acknowledgement from
    accidentally enabling live orders when paper mode was intended.
    """
    class FakeLiveBroker:
        def is_paper_mode(self): return False
        def is_connected(self): return True
        async def get_account(self): ...
    config = {
        # mode is still paper but acknowledged flipped on — common accident
        "trading": {"mode": "paper", "live": {"acknowledged": True}},
        "risk_limits": {},
    }
    gate = PreTradeRiskGate(FakeLiveBroker(), config)
    req = OrderRequest(
        symbol="AAPL", side=OrderSide.BUY,
        order_type=OrderType.LIMIT, quantity=1, limit_price=100.0,
    )
    decision = await gate.check(req)
    assert decision.rejected
    assert "not acknowledged" in decision.reason.lower()
