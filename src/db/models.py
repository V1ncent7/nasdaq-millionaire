"""SQLAlchemy ORM models for the trading execution layer.

Separate from src/data/models.py (Pydantic). These are the database tables.
"""
from __future__ import annotations

import uuid
from datetime import datetime, date

from sqlalchemy import (
    Boolean, Column, Date, DateTime, Float, ForeignKey,
    Index, Integer, String, Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class OrderRow(Base):
    __tablename__ = "orders"

    id = Column(String, primary_key=True, default=_new_uuid)
    symbol = Column(String, nullable=False)
    side = Column(String, nullable=False)          # 'buy' | 'sell'
    order_type = Column(String, nullable=False)    # 'market' | 'limit' | 'stop_loss' | 'bracket'
    quantity = Column(Float, nullable=False)
    limit_price = Column(Float, nullable=True)
    stop_price = Column(Float, nullable=True)
    status = Column(String, nullable=False, default="pending")
    # statuses: pending_approval | pending | submitted | partial_fill
    #           | filled | cancelled | rejected | expired
    broker_order_id = Column(String, nullable=True)
    filled_quantity = Column(Float, default=0.0)
    filled_avg_price = Column(Float, nullable=True)
    parent_order_id = Column(String, ForeignKey("orders.id"), nullable=True)
    analysis_id = Column(String, nullable=True)    # links to analysis_history
    source = Column(String, default="manual")      # 'auto' | 'manual' | 'signal_router'
    rejection_reason = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    executions = relationship("ExecutionRow", back_populates="order", lazy="select")

    __table_args__ = (
        Index("idx_orders_symbol_status", "symbol", "status"),
        Index("idx_orders_created", "created_at"),
    )


class ExecutionRow(Base):
    __tablename__ = "executions"

    id = Column(String, primary_key=True, default=_new_uuid)
    order_id = Column(String, ForeignKey("orders.id"), nullable=False)
    quantity = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    commission = Column(Float, default=0.0)
    executed_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    order = relationship("OrderRow", back_populates="executions")

    __table_args__ = (
        Index("idx_executions_order", "order_id"),
    )


class PositionRow(Base):
    __tablename__ = "positions"

    id = Column(String, primary_key=True, default=_new_uuid)
    symbol = Column(String, nullable=False, unique=True)
    quantity = Column(Float, nullable=False)
    cost_basis = Column(Float, nullable=False)     # average cost per share
    current_price = Column(Float, nullable=True)
    unrealized_pnl = Column(Float, nullable=True)
    realized_pnl = Column(Float, default=0.0)
    opened_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)


class DailySnapshotRow(Base):
    __tablename__ = "daily_snapshots"

    id = Column(String, primary_key=True, default=_new_uuid)
    date = Column(Date, nullable=False, unique=True)
    nav = Column(Float, nullable=False)            # net asset value
    cash = Column(Float, nullable=False)
    day_pnl = Column(Float, nullable=False)
    total_pnl = Column(Float, nullable=False)
    drawdown_pct = Column(Float, nullable=True)    # from peak NAV
    peak_nav = Column(Float, nullable=True)
    n_positions = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        Index("idx_snapshots_date", "date"),
    )


class AnalysisHistoryRow(Base):
    __tablename__ = "analysis_history"

    id = Column(String, primary_key=True, default=_new_uuid)
    symbol = Column(String, nullable=False)
    signal = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    price_at_signal = Column(Float, nullable=False)
    quant_score = Column(Float, nullable=True)
    risk_level = Column(String, nullable=True)
    max_position_pct = Column(Float, nullable=True)
    stop_loss_pct = Column(Float, nullable=True)
    price_target = Column(Float, nullable=True)
    recommendation_json = Column(Text, nullable=True)  # full FinalRecommendation serialized
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        Index("idx_analysis_symbol", "symbol", "created_at"),
    )


class AlertRow(Base):
    __tablename__ = "alerts"

    id = Column(String, primary_key=True, default=_new_uuid)
    alert_type = Column(String, nullable=False)
    # 'daily_loss' | 'drawdown' | 'concentration' | 'connection' | 'order_expired'
    severity = Column(String, nullable=False)      # 'info' | 'warning' | 'critical'
    message = Column(Text, nullable=False)
    acknowledged = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
