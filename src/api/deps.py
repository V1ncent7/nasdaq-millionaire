"""FastAPI dependency injection.

Provides broker, session, order manager, and position tracker
as FastAPI dependencies so routes stay thin.
"""
from __future__ import annotations

from typing import AsyncGenerator

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

# These are set at app startup via app.state
_broker = None
_session_factory = None
_order_manager = None
_position_tracker = None


def set_globals(broker, session_factory, order_manager, position_tracker):
    global _broker, _session_factory, _order_manager, _position_tracker
    _broker = broker
    _session_factory = session_factory
    _order_manager = order_manager
    _position_tracker = position_tracker


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with _session_factory() as session:
        async with session.begin():
            yield session


def get_broker():
    return _broker


def get_order_manager():
    return _order_manager


def get_position_tracker():
    return _position_tracker
