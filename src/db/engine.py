"""SQLAlchemy async engine factory.

Supports SQLite (default, local dev) and PostgreSQL (production).
Connection string is read from config; never hardcoded.
"""
from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker


def make_engine(config: dict) -> AsyncEngine:
    """Create async SQLAlchemy engine from config dict."""
    db_cfg = config.get("database", {})
    url = db_cfg.get("url", "sqlite+aiosqlite:///data/trading.db")
    echo = db_cfg.get("echo", False)
    return create_async_engine(url, echo=echo, future=True)


def make_session_factory(engine: AsyncEngine) -> sessionmaker:
    """Create an async session factory bound to the given engine."""
    return sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
