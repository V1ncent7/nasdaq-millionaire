"""Health and alert endpoints."""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_broker, get_session
from src.api.schemas import AlertResponse, HealthStatusResponse
from src.api.security import get_api_key
from src.db.repository import AlertRepository

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthStatusResponse)
async def health_check(
    broker=Depends(get_broker),
    session: AsyncSession = Depends(get_session),
    _key: str = Depends(get_api_key),
):
    alert_repo = AlertRepository(session)
    active_alerts = await alert_repo.list_active()
    connected = broker.is_connected() if broker else False
    paper = broker.is_paper_mode() if broker else True
    overall = "ok" if connected else "degraded"
    return HealthStatusResponse(
        status=overall,
        broker_connected=connected,
        broker_paper_mode=paper,
        active_alerts=len(active_alerts),
        checked_at=datetime.utcnow(),
    )


@router.get("/alerts", response_model=list[AlertResponse])
async def list_alerts(
    session: AsyncSession = Depends(get_session),
    _key: str = Depends(get_api_key),
):
    repo = AlertRepository(session)
    rows = await repo.list_active()
    return [
        AlertResponse(
            id=r.id,
            alert_type=r.alert_type,
            severity=r.severity,
            message=r.message,
            acknowledged=r.acknowledged,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.post("/alerts/{alert_id}/ack", response_model=AlertResponse)
async def acknowledge_alert(
    alert_id: str,
    session: AsyncSession = Depends(get_session),
    _key: str = Depends(get_api_key),
):
    repo = AlertRepository(session)
    await repo.acknowledge(alert_id)
    # Re-fetch to return updated state
    from sqlalchemy import select
    from src.db.models import AlertRow
    result = await session.execute(select(AlertRow).where(AlertRow.id == alert_id))
    row = result.scalar_one_or_none()
    if row is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Alert not found")
    return AlertResponse(
        id=row.id,
        alert_type=row.alert_type,
        severity=row.severity,
        message=row.message,
        acknowledged=row.acknowledged,
        created_at=row.created_at,
    )
