"""Tests for SignalRouter — signal-to-order routing logic."""
from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from src.broker.base import OrderResult, OrderStatus
from src.data.models import FinalRecommendation, RiskAssessment, Signal
from src.execution.signal_router import SignalRouter


def _make_recommendation(signal: Signal, confidence: float, price: float = 150.0) -> FinalRecommendation:
    return FinalRecommendation(
        symbol="AAPL",
        company_name="Apple Inc.",
        current_price=price,
        signal=signal,
        confidence=confidence,
        technical_summary="test",
        fundamental_summary="test",
        sentiment_summary="test",
        risk_assessment=RiskAssessment(
            agent_name="risk_manager",
            risk_level="MEDIUM",
            max_position_pct=5.0,
            stop_loss_pct=3.0,
            risk_reward_ratio=2.0,
            key_risks=["test risk"],
            reasoning="test",
        ),
        catalysts=["test catalyst"],
        generated_at=datetime.utcnow(),
    )


@pytest_asyncio.fixture
async def mock_order_manager():
    manager = AsyncMock()
    manager.place.return_value = OrderResult(
        internal_id="order-123",
        status=OrderStatus.PENDING_APPROVAL,
    )
    return manager


@pytest.mark.asyncio
async def test_auto_execute_disabled_no_order(db_session, base_config, mock_order_manager):
    config = {**base_config, "trading": {**base_config["trading"], "auto_execute": {"enabled": False}}}
    router = SignalRouter(mock_order_manager, db_session, config)
    rec = _make_recommendation(Signal.STRONG_BUY, 0.9)
    result = await router.route(rec, portfolio_nav=100_000.0)
    assert result is None
    mock_order_manager.place.assert_not_called()


@pytest.mark.asyncio
async def test_low_confidence_no_order(db_session, base_config, mock_order_manager):
    config = {**base_config}
    config["trading"]["auto_execute"]["enabled"] = True
    config["trading"]["auto_execute"]["min_confidence"] = 0.80
    router = SignalRouter(mock_order_manager, db_session, config)
    rec = _make_recommendation(Signal.STRONG_BUY, 0.70)  # below threshold
    result = await router.route(rec, portfolio_nav=100_000.0)
    assert result is None


@pytest.mark.asyncio
async def test_hold_signal_no_order(db_session, base_config, mock_order_manager):
    config = {**base_config}
    config["trading"]["auto_execute"]["enabled"] = True
    router = SignalRouter(mock_order_manager, db_session, config)
    rec = _make_recommendation(Signal.HOLD, 0.9)
    result = await router.route(rec, portfolio_nav=100_000.0)
    assert result is None


@pytest.mark.asyncio
async def test_strong_buy_creates_order(db_session, base_config, mock_order_manager):
    config = {**base_config}
    config["trading"]["auto_execute"]["enabled"] = True
    config["trading"]["auto_execute"]["min_confidence"] = 0.75
    config["trading"]["auto_execute"]["allowed_signals"] = ["STRONG_BUY", "STRONG_SELL"]
    router = SignalRouter(mock_order_manager, db_session, config)
    rec = _make_recommendation(Signal.STRONG_BUY, 0.85)
    result = await router.route(rec, portfolio_nav=100_000.0)
    assert result == "order-123"
    mock_order_manager.place.assert_called_once()
    call_args = mock_order_manager.place.call_args[0][0]
    assert call_args.symbol == "AAPL"
    assert call_args.side.value == "buy"


@pytest.mark.asyncio
async def test_analysis_always_saved(db_session, base_config, mock_order_manager):
    """Analysis should be saved to DB even when auto-execute is disabled."""
    config = {**base_config}
    config["trading"]["auto_execute"]["enabled"] = False
    router = SignalRouter(mock_order_manager, db_session, config)
    rec = _make_recommendation(Signal.STRONG_BUY, 0.9)
    await router.route(rec, portfolio_nav=100_000.0)

    from src.db.repository import AnalysisRepository
    repo = AnalysisRepository(db_session)
    history = await repo.list_for_symbol("AAPL")
    assert len(history) == 1
    assert history[0].signal == "STRONG_BUY"
