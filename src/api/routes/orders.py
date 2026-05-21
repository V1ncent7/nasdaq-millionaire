"""Order endpoints."""
from __future__ import annotations

from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_order_manager, get_session
from src.api.schemas import OrderCreateRequest, OrderRejectRequest, OrderResponse
from src.api.security import get_api_key
from src.broker.base import OrderRequest
from src.db.repository import OrderRepository

router = APIRouter(prefix="/orders", tags=["orders"])


def _row_to_response(row) -> OrderResponse:
    return OrderResponse(
        id=row.id,
        symbol=row.symbol,
        side=row.side,
        order_type=row.order_type,
        quantity=row.quantity,
        limit_price=row.limit_price,
        stop_price=row.stop_price,
        status=row.status,
        broker_order_id=row.broker_order_id,
        filled_quantity=row.filled_quantity or 0.0,
        filled_avg_price=row.filled_avg_price,
        rejection_reason=row.rejection_reason,
        analysis_id=row.analysis_id,
        source=row.source,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.get("", response_model=list[OrderResponse])
async def list_orders(
    status: str | None = None,
    symbol: str | None = None,
    since_hours: int = 24,
    session: AsyncSession = Depends(get_session),
    _key: str = Depends(get_api_key),
):
    repo = OrderRepository(session)
    since = datetime.utcnow() - timedelta(hours=since_hours)
    rows = await repo.list_since(since)
    if status:
        rows = [r for r in rows if r.status == status]
    if symbol:
        rows = [r for r in rows if r.symbol == symbol.upper()]
    return [_row_to_response(r) for r in rows]


@router.get("/{order_id}", response_model=OrderResponse)
async def get_order(
    order_id: str,
    session: AsyncSession = Depends(get_session),
    _key: str = Depends(get_api_key),
):
    repo = OrderRepository(session)
    row = await repo.get(order_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return _row_to_response(row)


@router.post("", response_model=OrderResponse, status_code=status.HTTP_201_CREATED)
async def create_order(
    body: OrderCreateRequest,
    order_manager=Depends(get_order_manager),
    _key: str = Depends(get_api_key),
):
    request = OrderRequest(
        symbol=body.symbol.upper(),
        side=body.side,
        order_type=body.order_type,
        quantity=body.quantity,
        limit_price=body.limit_price,
        stop_price=body.stop_price,
        source="manual",
    )
    result = await order_manager.place(request)
    return OrderResponse(
        id=result.internal_id,
        symbol=body.symbol.upper(),
        side=body.side.value,
        order_type=body.order_type.value,
        quantity=body.quantity,
        limit_price=body.limit_price,
        stop_price=body.stop_price,
        status=result.status.value,
        broker_order_id=result.broker_order_id,
        filled_quantity=result.filled_quantity,
        filled_avg_price=result.filled_avg_price,
        rejection_reason=result.rejection_reason,
        analysis_id=None,
        source="manual",
        created_at=result.submitted_at,
        updated_at=result.submitted_at,
    )


@router.post("/{order_id}/approve", response_model=OrderResponse)
async def approve_order(
    order_id: str,
    order_manager=Depends(get_order_manager),
    session: AsyncSession = Depends(get_session),
    _key: str = Depends(get_api_key),
):
    result = await order_manager.approve(order_id)
    repo = OrderRepository(session)
    row = await repo.get(order_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return _row_to_response(row)


@router.post("/{order_id}/reject", response_model=OrderResponse)
async def reject_order(
    order_id: str,
    body: OrderRejectRequest = OrderRejectRequest(),
    order_manager=Depends(get_order_manager),
    session: AsyncSession = Depends(get_session),
    _key: str = Depends(get_api_key),
):
    await order_manager.reject(order_id, body.reason)
    repo = OrderRepository(session)
    row = await repo.get(order_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return _row_to_response(row)


@router.delete("/{order_id}", response_model=OrderResponse)
async def cancel_order(
    order_id: str,
    order_manager=Depends(get_order_manager),
    session: AsyncSession = Depends(get_session),
    _key: str = Depends(get_api_key),
):
    result = await order_manager.cancel(order_id)
    repo = OrderRepository(session)
    row = await repo.get(order_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return _row_to_response(row)
