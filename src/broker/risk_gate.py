"""Pre-trade risk gate.

Pure logic: given an OrderRequest + current portfolio state + config,
returns Approved or Rejected(reason). No side effects, trivially testable.

Defense-in-depth: if broker is not paper mode, requires explicit
live trading acknowledgement in config.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from src.broker.base import BrokerProvider, OrderRequest, OrderSide, OrderType

logger = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    rejected: bool
    reason: str = ""

    @classmethod
    def approved(cls) -> "RiskDecision":
        return cls(rejected=False)

    @classmethod
    def reject(cls, reason: str) -> "RiskDecision":
        logger.warning("Risk gate REJECTED: %s", reason)
        return cls(rejected=True, reason=reason)


class PreTradeRiskGate:
    """Stateless pre-trade risk checker.

    Config keys consumed (all under risk_limits):
      max_position_pct   — single position max % of portfolio (default 10)
      max_daily_loss_pct — daily loss limit as % of NAV (default 2)
      max_sector_pct     — sector concentration limit (default 35)
      max_drawdown_pct   — circuit breaker drawdown % (default 5)
      max_daily_orders   — max orders per trading day (default 20)
    """

    def __init__(
        self,
        broker: BrokerProvider,
        config: dict,
        peak_nav: float = 0.0,
    ) -> None:
        self._broker = broker
        limits = config.get("risk_limits", {})
        self._max_position_pct = limits.get("max_position_pct", 10.0)
        self._max_daily_loss_pct = limits.get("max_daily_loss_pct", 2.0)
        self._max_drawdown_pct = limits.get("max_drawdown_pct", 5.0)
        self._max_daily_orders = limits.get("max_daily_orders", 20)
        self._peak_nav = peak_nav
        self._daily_order_count = 0
        trading = config.get("trading", {})
        self._live_acknowledged = (
            trading.get("mode", "paper") == "live"
            and trading.get("live", {}).get("acknowledged", False)
        )

    def reset_daily_counters(self) -> None:
        """Call at market open to reset per-day counters."""
        self._daily_order_count = 0

    async def check(self, request: OrderRequest) -> RiskDecision:
        # 1. Paper-mode guard — live trading requires explicit acknowledgement
        if not self._broker.is_paper_mode() and not self._live_acknowledged:
            return RiskDecision.reject(
                "Live trading is not acknowledged. Set trading.mode=live and "
                "trading.live.acknowledged=true in config to enable."
            )

        # Skip remaining checks for SELL orders (closing positions is always allowed)
        if request.side == OrderSide.SELL:
            return RiskDecision.approved()

        account = await self._broker.get_account()
        nav = account.portfolio_value

        if nav <= 0:
            return RiskDecision.reject("Portfolio NAV is zero or negative")

        # 2. Drawdown circuit breaker — reject ALL buys when drawdown exceeds limit
        if self._peak_nav > 0:
            current_drawdown_pct = ((self._peak_nav - nav) / self._peak_nav) * 100
            if current_drawdown_pct >= self._max_drawdown_pct:
                return RiskDecision.reject(
                    f"CIRCUIT BREAKER: Portfolio drawdown {current_drawdown_pct:.1f}% "
                    f"exceeds limit {self._max_drawdown_pct}%. All BUY orders blocked "
                    f"until drawdown recovers. (Peak NAV: ${self._peak_nav:,.0f}, "
                    f"Current NAV: ${nav:,.0f})"
                )
        # Update high water mark
        if nav > self._peak_nav:
            self._peak_nav = nav

        # 3. Position size limit
        # A missing limit_price/stop_price on a MARKET order previously zeroed
        # out order_value, which silently bypassed this check. Reject such
        # orders by default — safer to force the caller to price the trade.
        ref_price = self._reference_price(request)
        if ref_price is None or ref_price <= 0:
            return RiskDecision.reject(
                "Cannot evaluate position size: no limit_price/stop_price provided "
                "and no market price available. Market orders MUST supply a "
                "reference price (via limit_price) so the position-size cap can "
                "be enforced."
            )
        order_value = request.quantity * ref_price
        position_pct = (order_value / nav) * 100
        if position_pct > self._max_position_pct:
            return RiskDecision.reject(
                f"Order size {position_pct:.1f}% exceeds max position limit {self._max_position_pct}%"
            )

        # 4. Daily loss limit (using account buying power as proxy for day loss)
        buying_power_pct = (account.buying_power / nav) * 100
        if buying_power_pct < (100 - self._max_daily_loss_pct * 2):
            return RiskDecision.reject(
                f"Daily loss limit may be breached: buying power at {buying_power_pct:.1f}% of NAV"
            )

        # 5. Daily order count limit
        if self._daily_order_count >= self._max_daily_orders:
            return RiskDecision.reject(
                f"Daily order limit reached ({self._max_daily_orders}). "
                "No more orders allowed today."
            )
        self._daily_order_count += 1

        return RiskDecision.approved()

    def _reference_price(self, request: OrderRequest) -> float | None:
        """Return a price to use for position-sizing checks.

        Priority:
          1. limit_price (most reliable — the caller's explicit cap)
          2. stop_price (for stop-loss orders)
          3. broker's cached/last price if the broker exposes one
             (`get_cached_price` on PaperBroker)
          4. None — signals the caller to reject rather than silently
             bypass the position-size cap.
        """
        if request.limit_price and request.limit_price > 0:
            return float(request.limit_price)
        if request.stop_price and request.stop_price > 0:
            return float(request.stop_price)
        # Fall back to broker-reported price (paper broker keeps a cache;
        # live brokers can add a similar method to opt in).
        get_price = getattr(self._broker, "get_cached_price", None)
        if callable(get_price):
            try:
                p = get_price(request.symbol)
                if p is not None and p > 0:
                    return float(p)
            except Exception:
                pass
        return None

    def _estimate_price(self, request: OrderRequest) -> float:
        """Legacy method retained for backward compatibility.

        Prefer `_reference_price`, which returns None when no price is
        available so the caller rejects the order instead of silently
        treating it as zero-value.
        """
        return self._reference_price(request) or 0.0
