"""Position and portfolio endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_position_tracker, get_session
from src.api.schemas import PortfolioSummaryResponse, PositionResponse
from src.api.security import get_api_key
from src.db.repository import PositionRepository, SnapshotRepository

router = APIRouter(prefix="/positions", tags=["positions"])


@router.get("", response_model=list[PositionResponse])
async def list_positions(
    session: AsyncSession = Depends(get_session),
    _key: str = Depends(get_api_key),
):
    repo = PositionRepository(session)
    rows = await repo.list_all()
    result = []
    for r in rows:
        mv = (r.current_price or r.cost_basis) * r.quantity
        ret_pct = None
        if r.cost_basis and r.cost_basis > 0 and r.current_price:
            ret_pct = ((r.current_price - r.cost_basis) / r.cost_basis) * 100
        result.append(PositionResponse(
            symbol=r.symbol,
            quantity=r.quantity,
            cost_basis=r.cost_basis,
            current_price=r.current_price,
            unrealized_pnl=r.unrealized_pnl,
            realized_pnl=r.realized_pnl or 0.0,
            market_value=mv,
            return_pct=ret_pct,
            opened_at=r.opened_at,
            updated_at=r.updated_at,
        ))
    return result


@router.get("/summary", response_model=PortfolioSummaryResponse)
async def portfolio_summary(
    position_tracker=Depends(get_position_tracker),
    _key: str = Depends(get_api_key),
):
    summary = await position_tracker.get_summary()
    return PortfolioSummaryResponse(
        nav=summary.nav,
        cash=summary.cash,
        total_market_value=summary.total_market_value,
        unrealized_pnl=summary.unrealized_pnl,
        realized_pnl=summary.realized_pnl,
        day_pnl=summary.day_pnl,
        drawdown_pct=summary.drawdown_pct,
        n_positions=summary.n_positions,
        updated_at=summary.updated_at,
    )
