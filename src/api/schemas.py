"""Pydantic request/response schemas for the REST API.

Separate from src/broker/base.py (internal models) and
src/data/models.py (analysis models).
"""
from __future__ import annotations

from datetime import datetime, date
from typing import Optional

from pydantic import BaseModel, Field

from src.broker.base import OrderSide, OrderStatus, OrderType


# ---------------------------------------------------------------------------
# Order schemas
# ---------------------------------------------------------------------------

class OrderCreateRequest(BaseModel):
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float = Field(gt=0)
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    take_profit_price: Optional[float] = None


class OrderResponse(BaseModel):
    id: str
    symbol: str
    side: str
    order_type: str
    quantity: float
    limit_price: Optional[float]
    stop_price: Optional[float]
    status: str
    broker_order_id: Optional[str]
    filled_quantity: float
    filled_avg_price: Optional[float]
    rejection_reason: Optional[str]
    analysis_id: Optional[str]
    source: str
    created_at: datetime
    updated_at: datetime


class OrderRejectRequest(BaseModel):
    reason: str = "Manually rejected"


# ---------------------------------------------------------------------------
# Position schemas
# ---------------------------------------------------------------------------

class PositionResponse(BaseModel):
    symbol: str
    quantity: float
    cost_basis: float
    current_price: Optional[float]
    unrealized_pnl: Optional[float]
    realized_pnl: float
    market_value: Optional[float]
    return_pct: Optional[float]
    opened_at: datetime
    updated_at: datetime


class PortfolioSummaryResponse(BaseModel):
    nav: float
    cash: float
    total_market_value: float
    unrealized_pnl: float
    realized_pnl: float
    day_pnl: float
    drawdown_pct: float
    n_positions: int
    updated_at: datetime


# ---------------------------------------------------------------------------
# Analysis schemas
# ---------------------------------------------------------------------------

class AnalysisTriggerRequest(BaseModel):
    symbols: list[str] = Field(min_length=1, max_length=10)
    with_debate: bool = False
    with_philosophy: bool = False


class AnalysisTriggerResponse(BaseModel):
    job_id: str
    symbols: list[str]
    status: str = "queued"
    queued_at: datetime = Field(default_factory=datetime.utcnow)


class AnalysisHistoryResponse(BaseModel):
    id: str
    symbol: str
    signal: str
    confidence: float
    price_at_signal: float
    quant_score: Optional[float]
    risk_level: Optional[str]
    price_target: Optional[float]
    created_at: datetime


# ---------------------------------------------------------------------------
# Performance schemas
# ---------------------------------------------------------------------------

class DailySnapshotResponse(BaseModel):
    date: date
    nav: float
    cash: float
    day_pnl: float
    total_pnl: float
    drawdown_pct: Optional[float]
    n_positions: Optional[int]


class PerformanceMetricsResponse(BaseModel):
    total_return_pct: float
    max_drawdown_pct: float
    win_rate_pct: Optional[float]
    total_trades: int
    days_tracked: int


# ---------------------------------------------------------------------------
# Health / Alert schemas
# ---------------------------------------------------------------------------

class HealthStatusResponse(BaseModel):
    status: str                     # 'ok' | 'degraded' | 'error'
    broker_connected: bool
    broker_paper_mode: bool
    active_alerts: int
    checked_at: datetime = Field(default_factory=datetime.utcnow)


class AlertResponse(BaseModel):
    id: str
    alert_type: str
    severity: str
    message: str
    acknowledged: bool
    created_at: datetime
