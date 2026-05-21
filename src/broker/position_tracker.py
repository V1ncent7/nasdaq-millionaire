"""Position Tracker — real-time portfolio state.

Refreshes mark-to-market prices from yfinance every 60 seconds.
Computes unrealized P&L, realized P&L, and portfolio-level metrics.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from src.broker.base import BrokerProvider
from src.db.models import PositionRow
from src.db.repository import PositionRepository

logger = logging.getLogger(__name__)

PRICE_REFRESH_INTERVAL = 60  # seconds


@dataclass
class PortfolioSummary:
    nav: float
    cash: float
    total_market_value: float
    unrealized_pnl: float
    realized_pnl: float
    day_pnl: float
    drawdown_pct: float
    n_positions: int
    updated_at: datetime


class PositionTracker:
    """Maintains the real-time view of all open positions.

    Call start_refresh_loop() to begin periodic price updates.
    Call stop() to shut down the loop gracefully.
    """

    def __init__(
        self,
        broker: BrokerProvider,
        session: AsyncSession,
        peak_nav: float = 0.0,
    ) -> None:
        self._broker = broker
        self._session = session
        self._peak_nav = peak_nav
        self._day_start_nav: float | None = None
        self._running = False
        self._task: asyncio.Task | None = None

    async def start_refresh_loop(self) -> None:
        """Begin background price refresh. Call once at startup."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._refresh_loop())
        logger.info("PositionTracker price refresh loop started (interval=%ds)", PRICE_REFRESH_INTERVAL)

    async def stop(self) -> None:
        """Gracefully stop the price refresh loop."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def get_summary(self) -> PortfolioSummary:
        """Return current portfolio summary with latest prices."""
        account = await self._broker.get_account()
        positions = await self._broker.get_positions()

        total_market_value = sum(p.market_value for p in positions)
        unrealized_pnl = sum(p.unrealized_pnl for p in positions)

        pos_repo = PositionRepository(self._session)
        db_positions = await pos_repo.list_all()
        realized_pnl = sum(r.realized_pnl or 0.0 for r in db_positions)

        nav = account.cash + total_market_value
        if nav > self._peak_nav:
            self._peak_nav = nav

        drawdown_pct = 0.0
        if self._peak_nav > 0:
            drawdown_pct = ((self._peak_nav - nav) / self._peak_nav) * 100

        day_pnl = 0.0
        if self._day_start_nav is not None and self._day_start_nav > 0:
            day_pnl = nav - self._day_start_nav

        return PortfolioSummary(
            nav=nav,
            cash=account.cash,
            total_market_value=total_market_value,
            unrealized_pnl=unrealized_pnl,
            realized_pnl=realized_pnl,
            day_pnl=day_pnl,
            drawdown_pct=drawdown_pct,
            n_positions=len(positions),
            updated_at=datetime.utcnow(),
        )

    def set_day_start_nav(self, nav: float) -> None:
        """Called at market open to capture baseline for day P&L."""
        self._day_start_nav = nav

    # ------------------------------------------------------------------
    # Price refresh
    # ------------------------------------------------------------------

    async def _refresh_loop(self) -> None:
        while self._running:
            try:
                await self._refresh_prices()
            except Exception:
                logger.exception("Price refresh failed")
            await asyncio.sleep(PRICE_REFRESH_INTERVAL)

    async def _refresh_prices(self) -> None:
        """Fetch latest prices from yfinance and update positions."""
        pos_repo = PositionRepository(self._session)
        positions = await pos_repo.list_all()
        if not positions:
            return

        symbols = [p.symbol for p in positions]
        prices = await _fetch_prices(symbols)

        for pos in positions:
            price = prices.get(pos.symbol)
            if price is None or price <= 0:
                continue
            pos.current_price = price
            pos.unrealized_pnl = (price - pos.cost_basis) * pos.quantity
            pos.updated_at = datetime.utcnow()
            await pos_repo.upsert(pos)

        logger.debug("Prices refreshed for %d positions", len(positions))

    async def reconcile_with_broker(self) -> None:
        """On startup: sync local DB positions with broker's live state."""
        broker_positions = await self._broker.get_positions()
        pos_repo = PositionRepository(self._session)

        broker_map = {p.symbol: p for p in broker_positions}
        db_positions = await pos_repo.list_all()
        db_map = {p.symbol: p for p in db_positions}

        # Add/update positions present in broker
        for symbol, bp in broker_map.items():
            row = PositionRow(
                symbol=symbol,
                quantity=bp.quantity,
                cost_basis=bp.cost_basis,
                current_price=bp.current_price,
                unrealized_pnl=bp.unrealized_pnl,
                realized_pnl=db_map.get(symbol, PositionRow()).realized_pnl or 0.0,
            )
            await pos_repo.upsert(row)

        # Remove positions no longer at broker
        for symbol in db_map:
            if symbol not in broker_map:
                logger.warning("Removing stale position %s (not in broker state)", symbol)
                await pos_repo.delete(symbol)

        logger.info("Reconciled %d positions with broker", len(broker_map))


async def _fetch_prices(symbols: list[str]) -> dict[str, float]:
    """Fetch latest prices via yfinance (runs in thread pool to avoid blocking)."""
    import asyncio
    import functools

    def _sync_fetch(syms: list[str]) -> dict[str, float]:
        try:
            import yfinance as yf
            data = yf.download(syms, period="1d", interval="1m", progress=False, auto_adjust=True)
            if data.empty:
                return {}
            close = data["Close"]
            result = {}
            for sym in syms:
                try:
                    val = close[sym].dropna().iloc[-1] if len(syms) > 1 else close.dropna().iloc[-1]
                    result[sym] = float(val)
                except Exception:
                    pass
            return result
        except Exception:
            logger.exception("yfinance price fetch failed")
            return {}

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, functools.partial(_sync_fetch, symbols))
