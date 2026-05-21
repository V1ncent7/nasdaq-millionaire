"""FastAPI application factory.

Usage:
    from src.api.app import create_app
    app = create_app(config)

Or via server.py entry point:
    uvicorn server:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api import deps
from src.api.routes import health, orders, positions, ws
from src.broker.orders import OrderManager
from src.broker.paper import PaperBroker
from src.broker.position_tracker import PositionTracker
from src.broker.risk_gate import PreTradeRiskGate
from src.db.engine import make_engine, make_session_factory
from src.db.models import Base

logger = logging.getLogger(__name__)

_LIVE_BANNER = "!!! LIVE TRADING MODE — real money at risk !!!"
_PAPER_BANNER = "*** PAPER TRADING MODE — no real money at risk ***"


def create_app(config: dict) -> FastAPI:
    api_cfg = config.get("api", {})
    cors_origins = api_cfg.get("cors_origins", ["http://localhost:3000"])

    app = FastAPI(
        title="Nasdaq Millionaire Trading API",
        description="Trading execution and monitoring for the Nasdaq-Millionaire quant platform",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(orders.router, prefix="/api/v1")
    app.include_router(positions.router, prefix="/api/v1")
    app.include_router(health.router, prefix="/api/v1")
    app.include_router(ws.router)

    @app.on_event("startup")
    async def startup():
        trading_cfg = config.get("trading", {})
        mode = trading_cfg.get("mode", "paper")

        if mode == "live":
            logger.critical(_LIVE_BANNER)
            print(f"\n{'!'*60}\n{_LIVE_BANNER}\n{'!'*60}\n")
        else:
            logger.warning(_PAPER_BANNER)
            print(f"\n{'*'*60}\n{_PAPER_BANNER}\n{'*'*60}\n")

        # Database
        engine = make_engine(config)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        session_factory = make_session_factory(engine)

        # Broker (paper is always default)
        paper_cfg = trading_cfg.get("paper", {})
        initial_cash = paper_cfg.get("initial_cash", 100_000.0)

        async with session_factory() as session:
            broker = PaperBroker(session, initial_cash=initial_cash)
            risk_gate = PreTradeRiskGate(broker, config)
            require_approval = trading_cfg.get("auto_execute", {}).get("confirmation_required", True)
            order_manager = OrderManager(broker, risk_gate, session, require_approval=require_approval)
            position_tracker = PositionTracker(broker, session)
            await position_tracker.reconcile_with_broker()
            await position_tracker.start_refresh_loop()

        deps.set_globals(broker, session_factory, order_manager, position_tracker)
        logger.info("Trading API started — mode=%s", mode)

    @app.on_event("shutdown")
    async def shutdown():
        tracker = deps.get_position_tracker()
        if tracker:
            await tracker.stop()

    return app
