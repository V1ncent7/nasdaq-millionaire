"""Broker abstraction layer.

BrokerProvider is a typing.Protocol — all broker implementations
(paper, Alpaca, future brokers) satisfy this interface.
Pydantic models define the canonical request/response types.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Callable, Protocol, runtime_checkable

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP_LOSS = "stop_loss"
    BRACKET = "bracket"  # entry + stop + take-profit


class OrderStatus(str, Enum):
    PENDING_APPROVAL = "pending_approval"
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL_FILL = "partial_fill"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class OrderRequest(BaseModel):
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float = Field(gt=0)
    limit_price: float | None = None    # required for LIMIT
    stop_price: float | None = None     # required for STOP_LOSS / BRACKET
    take_profit_price: float | None = None  # optional for BRACKET
    analysis_id: str | None = None      # links order to originating analysis
    source: str = "manual"              # 'manual' | 'signal_router'


class OrderResult(BaseModel):
    internal_id: str
    broker_order_id: str | None = None
    status: OrderStatus
    filled_quantity: float = 0.0
    filled_avg_price: float | None = None
    rejection_reason: str | None = None
    submitted_at: datetime = Field(default_factory=datetime.utcnow)


class BrokerPosition(BaseModel):
    symbol: str
    quantity: float
    cost_basis: float       # avg cost per share
    current_price: float
    unrealized_pnl: float
    market_value: float


class AccountInfo(BaseModel):
    cash: float
    portfolio_value: float
    buying_power: float
    is_paper: bool


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class BrokerProvider(Protocol):
    """Interface every broker implementation must satisfy."""

    async def submit_order(self, request: OrderRequest) -> OrderResult: ...
    async def cancel_order(self, broker_order_id: str) -> OrderResult: ...
    async def get_order_status(self, broker_order_id: str) -> OrderStatus: ...
    async def get_positions(self) -> list[BrokerPosition]: ...
    async def get_account(self) -> AccountInfo: ...
    async def subscribe_order_updates(self, callback: Callable[[OrderResult], None]) -> None: ...

    def is_connected(self) -> bool: ...
    def is_paper_mode(self) -> bool:
        """MUST return True for paper/simulation brokers.

        The risk gate and signal router check this before every order.
        Live brokers return False only when explicitly configured.
        """
        ...
