"""Shared pytest fixtures for the trading execution test suite."""
from __future__ import annotations

import asyncio
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from src.db.models import Base


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def db_session():
    """In-memory SQLite session — no files created, isolated per test."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        async with session.begin():
            yield session

    await engine.dispose()


@pytest.fixture
def base_config():
    return {
        "trading": {
            "mode": "paper",
            "paper": {"initial_cash": 100_000.0},
            "live": {"acknowledged": False},
            "auto_execute": {
                "enabled": False,
                "min_confidence": 0.75,
                "allowed_signals": ["STRONG_BUY", "STRONG_SELL"],
                "confirmation_required": True,
            },
        },
        "risk_limits": {
            "max_position_pct": 10.0,
            "max_daily_loss_pct": 2.0,
            "max_drawdown_pct": 5.0,
        },
        "database": {"url": "sqlite+aiosqlite:///:memory:"},
        "api": {"host": "127.0.0.1", "port": 8000},
    }
