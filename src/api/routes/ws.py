"""WebSocket endpoints — live P&L and order event streams."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.api.deps import get_position_tracker

logger = logging.getLogger(__name__)

router = APIRouter(tags=["websocket"])

_pnl_clients: list[WebSocket] = []
_order_clients: list[WebSocket] = []


@router.websocket("/ws/portfolio")
async def portfolio_stream(websocket: WebSocket):
    """Streams portfolio summary every 5 seconds."""
    await websocket.accept()
    _pnl_clients.append(websocket)
    tracker = get_position_tracker()
    try:
        while True:
            try:
                summary = await tracker.get_summary()
                payload = {
                    "type": "portfolio_update",
                    "nav": summary.nav,
                    "cash": summary.cash,
                    "unrealized_pnl": summary.unrealized_pnl,
                    "realized_pnl": summary.realized_pnl,
                    "day_pnl": summary.day_pnl,
                    "drawdown_pct": summary.drawdown_pct,
                    "n_positions": summary.n_positions,
                    "updated_at": summary.updated_at.isoformat(),
                }
                await websocket.send_text(json.dumps(payload))
            except Exception:
                logger.exception("Portfolio stream error")
            await asyncio.sleep(5)
    except WebSocketDisconnect:
        pass
    finally:
        _pnl_clients.remove(websocket)


@router.websocket("/ws/orders")
async def order_stream(websocket: WebSocket):
    """Streams real-time order status events."""
    await websocket.accept()
    _order_clients.append(websocket)
    try:
        # Keep connection alive; events are pushed by broadcast_order_event()
        while True:
            await asyncio.sleep(30)
            await websocket.send_text(json.dumps({"type": "heartbeat", "ts": datetime.utcnow().isoformat()}))
    except WebSocketDisconnect:
        pass
    finally:
        if websocket in _order_clients:
            _order_clients.remove(websocket)


async def broadcast_order_event(event: dict) -> None:
    """Called by OrderManager callbacks to push events to all connected clients."""
    payload = json.dumps(event)
    dead = []
    for ws in list(_order_clients):
        try:
            await ws.send_text(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in _order_clients:
            _order_clients.remove(ws)
