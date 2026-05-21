"""Feedback Loop — closes the learning cycle.

When a position is fully closed (sold), retrieves the original analysis
from the database and feeds the realized return into the episodic memory
system, replacing the manual --reflect CLI workflow.
"""
from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from src.broker.base import OrderResult, OrderStatus
from src.data.models import FinalRecommendation
from src.db.repository import AnalysisRepository, OrderRepository

logger = logging.getLogger(__name__)


class FeedbackLoop:
    """Connects trade outcomes to the episodic memory system."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def on_fill(self, fill_result: OrderResult) -> None:
        """Called when an order is fully filled.

        If the order was a SELL and originated from the signal router
        (has an analysis_id), reflect on the trade outcome.
        """
        if fill_result.status != OrderStatus.FILLED:
            return
        if not fill_result.internal_id:
            return

        order_repo = OrderRepository(self._session)
        order = await order_repo.get(fill_result.internal_id)
        if order is None or order.side != "sell" or not order.analysis_id:
            return

        analysis_repo = AnalysisRepository(self._session)
        analysis_row = await analysis_repo.get(order.analysis_id)
        if analysis_row is None:
            return

        fill_price = fill_result.filled_avg_price
        if fill_price is None:
            return

        try:
            recommendation = FinalRecommendation.model_validate_json(
                analysis_row.recommendation_json
            )
        except Exception:
            logger.exception("Failed to deserialize recommendation for feedback loop")
            return

        await self._reflect(recommendation, fill_price)

    async def _reflect(self, recommendation: FinalRecommendation, exit_price: float) -> None:
        """Run LLM reflection and store in episodic memory."""
        try:
            from src.memory.episodic import EpisodicMemory
            memory = EpisodicMemory()
            return_pct = (
                (exit_price - recommendation.current_price) / recommendation.current_price
            ) * 100

            logger.info(
                "Feedback loop: %s entered at %.2f, exited at %.2f (%.1f%%)",
                recommendation.symbol,
                recommendation.current_price,
                exit_price,
                return_pct,
            )

            # EpisodicMemory.reflect_and_remember expects (symbol, price_after)
            # matching the existing --reflect CLI workflow
            await _run_in_thread(
                memory.reflect_and_remember,
                recommendation.symbol,
                exit_price,
            )
        except ImportError:
            logger.warning("EpisodicMemory not available — skipping feedback reflection")
        except Exception:
            logger.exception("Feedback reflection failed")


async def _run_in_thread(fn, *args):
    import asyncio
    import functools
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, functools.partial(fn, *args))
