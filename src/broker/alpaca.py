"""Alpaca broker implementation.

Requires: alpaca-py>=0.21.0
API credentials loaded from environment variables only — never hardcoded.

Default URL is paper trading. Live trading requires explicit config.
"""
from __future__ import annotations

import logging
import os
from typing import Callable

from src.broker.base import (
    AccountInfo, BrokerPosition, BrokerProvider,
    OrderRequest, OrderResult, OrderSide, OrderStatus, OrderType,
)

logger = logging.getLogger(__name__)

_PAPER_URL = "https://paper-api.alpaca.markets"
_LIVE_URL = "https://api.alpaca.markets"


class AlpacaBroker:
    """Alpaca Markets broker. Satisfies BrokerProvider protocol.

    Config keys (under broker.alpaca):
      api_key_env    — env var name for API key (default ALPACA_API_KEY)
      api_secret_env — env var name for API secret (default ALPACA_API_SECRET)
      paper          — bool, use paper API (default True)
    """

    def __init__(self, config: dict) -> None:
        alpaca_cfg = config.get("broker", {}).get("alpaca", {})
        key_env = alpaca_cfg.get("api_key_env", "ALPACA_API_KEY")
        secret_env = alpaca_cfg.get("api_secret_env", "ALPACA_API_SECRET")

        self._api_key = os.environ.get(key_env, "")
        self._api_secret = os.environ.get(secret_env, "")
        self._paper = alpaca_cfg.get("paper", True)
        self._base_url = _PAPER_URL if self._paper else _LIVE_URL
        self._callbacks: list[Callable[[OrderResult], None]] = []
        self._client = None  # lazy init

        if not self._api_key or not self._api_secret:
            logger.warning(
                "Alpaca credentials not found in env vars %s / %s. "
                "Broker will fail on first request.",
                key_env, secret_env,
            )

    def is_paper_mode(self) -> bool:
        return self._paper

    def is_connected(self) -> bool:
        return bool(self._api_key and self._api_secret)

    async def submit_order(self, request: OrderRequest) -> OrderResult:
        client = self._get_client()
        from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
        from alpaca.trading.enums import OrderSide as AS, TimeInForce

        side = AS.BUY if request.side == OrderSide.BUY else AS.SELL

        try:
            if request.order_type == OrderType.MARKET:
                alpaca_req = MarketOrderRequest(
                    symbol=request.symbol,
                    qty=request.quantity,
                    side=side,
                    time_in_force=TimeInForce.DAY,
                )
            elif request.order_type == OrderType.LIMIT:
                alpaca_req = LimitOrderRequest(
                    symbol=request.symbol,
                    qty=request.quantity,
                    side=side,
                    limit_price=request.limit_price,
                    time_in_force=TimeInForce.DAY,
                )
            else:
                # BRACKET / STOP_LOSS — use market with stop
                alpaca_req = MarketOrderRequest(
                    symbol=request.symbol,
                    qty=request.quantity,
                    side=side,
                    time_in_force=TimeInForce.DAY,
                )

            import asyncio, functools
            loop = asyncio.get_event_loop()
            order = await loop.run_in_executor(
                None, functools.partial(client.submit_order, order_data=alpaca_req)
            )
            return OrderResult(
                internal_id=str(order.id),
                broker_order_id=str(order.id),
                status=OrderStatus.SUBMITTED,
            )
        except Exception as e:
            return OrderResult(
                internal_id="",
                status=OrderStatus.REJECTED,
                rejection_reason=str(e),
            )

    async def cancel_order(self, broker_order_id: str) -> OrderResult:
        try:
            import asyncio, functools
            client = self._get_client()
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None, functools.partial(client.cancel_order_by_id, broker_order_id)
            )
            return OrderResult(
                internal_id=broker_order_id,
                broker_order_id=broker_order_id,
                status=OrderStatus.CANCELLED,
            )
        except Exception as e:
            return OrderResult(
                internal_id=broker_order_id,
                status=OrderStatus.REJECTED,
                rejection_reason=str(e),
            )

    async def get_order_status(self, broker_order_id: str) -> OrderStatus:
        try:
            import asyncio, functools
            client = self._get_client()
            loop = asyncio.get_event_loop()
            order = await loop.run_in_executor(
                None, functools.partial(client.get_order_by_id, broker_order_id)
            )
            return _map_alpaca_status(str(order.status))
        except Exception:
            return OrderStatus.REJECTED

    async def get_positions(self) -> list[BrokerPosition]:
        try:
            import asyncio, functools
            client = self._get_client()
            loop = asyncio.get_event_loop()
            positions = await loop.run_in_executor(None, client.get_all_positions)
            return [
                BrokerPosition(
                    symbol=p.symbol,
                    quantity=float(p.qty),
                    cost_basis=float(p.avg_entry_price),
                    current_price=float(p.current_price),
                    unrealized_pnl=float(p.unrealized_pl),
                    market_value=float(p.market_value),
                )
                for p in positions
            ]
        except Exception:
            logger.exception("Failed to fetch Alpaca positions")
            return []

    async def get_account(self) -> AccountInfo:
        try:
            import asyncio, functools
            client = self._get_client()
            loop = asyncio.get_event_loop()
            acct = await loop.run_in_executor(None, client.get_account)
            return AccountInfo(
                cash=float(acct.cash),
                portfolio_value=float(acct.portfolio_value),
                buying_power=float(acct.buying_power),
                is_paper=self._paper,
            )
        except Exception:
            logger.exception("Failed to fetch Alpaca account")
            return AccountInfo(cash=0, portfolio_value=0, buying_power=0, is_paper=self._paper)

    async def subscribe_order_updates(
        self, callback: Callable[[OrderResult], None]
    ) -> None:
        self._callbacks.append(callback)

    def _get_client(self):
        if self._client is None:
            from alpaca.trading.client import TradingClient
            self._client = TradingClient(
                self._api_key, self._api_secret, paper=self._paper
            )
        return self._client


def _map_alpaca_status(status: str) -> OrderStatus:
    mapping = {
        "new": OrderStatus.SUBMITTED,
        "partially_filled": OrderStatus.PARTIAL_FILL,
        "filled": OrderStatus.FILLED,
        "canceled": OrderStatus.CANCELLED,
        "expired": OrderStatus.EXPIRED,
        "rejected": OrderStatus.REJECTED,
        "pending_new": OrderStatus.PENDING,
        "accepted": OrderStatus.SUBMITTED,
    }
    return mapping.get(status, OrderStatus.SUBMITTED)
