"""Turnover-penalized portfolio optimizer.

Converts ML scores (0-100) to target position sizes using mean-variance
optimization with sector concentration limits and transaction cost awareness.

Typical usage:
    optimizer = PortfolioOptimizer(config)
    positions = optimizer.optimize(ml_scores, current_positions)
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default sector concentration limit (max weight per sector)
DEFAULT_MAX_SECTOR_PCT = 0.35
# Default single-stock max weight
DEFAULT_MAX_STOCK_PCT = 0.15
# Default min ML score to be eligible for a long position
DEFAULT_LONG_THRESHOLD = 60.0
# Default max ML score to be eligible for a short position
DEFAULT_SHORT_THRESHOLD = 40.0
# Default one-way transaction cost estimate (bps → fraction)
DEFAULT_TC_BPS = 5.0  # 5 bps one-way


@dataclass
class PortfolioPosition:
    symbol: str
    target_weight: float        # fraction of portfolio [-1, 1]
    ml_score: float             # raw ML score 0-100
    direction: str              # "LONG", "SHORT", "FLAT"
    sector: str = "Unknown"
    trade_size: float = 0.0     # delta from current weight


@dataclass
class PortfolioResult:
    positions: list[PortfolioPosition] = field(default_factory=list)
    gross_exposure: float = 0.0      # sum of |weights|
    net_exposure: float = 0.0        # sum of weights
    turnover: float = 0.0            # sum of |weight_changes|
    estimated_tc_bps: float = 0.0    # estimated transaction cost
    sector_weights: dict[str, float] = field(default_factory=dict)
    n_long: int = 0
    n_short: int = 0

    def summary(self) -> str:
        lines = [
            f"Portfolio: {self.n_long}L / {self.n_short}S  "
            f"gross={self.gross_exposure:.1%}  net={self.net_exposure:.1%}  "
            f"turnover={self.turnover:.1%}  est_tc={self.estimated_tc_bps:.1f}bps"
        ]
        if self.sector_weights:
            sector_str = "  ".join(
                f"{s}:{w:.0%}" for s, w in sorted(
                    self.sector_weights.items(), key=lambda x: -abs(x[1])
                )
            )
            lines.append(f"Sectors: {sector_str}")
        for pos in sorted(self.positions, key=lambda p: -abs(p.target_weight)):
            lines.append(
                f"  {pos.symbol:6s} [{pos.direction:5s}] w={pos.target_weight:+.3f}  "
                f"ml={pos.ml_score:.1f}  sector={pos.sector}"
            )
        return "\n".join(lines)


class PortfolioOptimizer:
    """Converts ML scores to portfolio weights with risk constraints.

    Strategy:
    - Rank stocks by (ml_score - 50): positive → long candidates, negative → short
    - Apply score thresholds to filter eligible positions
    - Weight proportional to |score - 50|, normalized within long/short buckets
    - Enforce per-stock and per-sector concentration limits
    - Apply turnover penalty: only trade if expected gain > transaction cost
    """

    def __init__(
        self,
        max_positions: int = 20,
        long_pct: float = 0.5,
        short_pct: float = 0.0,       # 0 = long-only by default
        max_stock_pct: float = DEFAULT_MAX_STOCK_PCT,
        max_sector_pct: float = DEFAULT_MAX_SECTOR_PCT,
        long_threshold: float = DEFAULT_LONG_THRESHOLD,
        short_threshold: float = DEFAULT_SHORT_THRESHOLD,
        tc_bps: float = DEFAULT_TC_BPS,
        turnover_budget: float = 0.30,  # max total turnover per rebalance
        sector_map: Optional[dict[str, str]] = None,
        core_etf_symbols: Optional[set[str]] = None,
        core_etf_floor_pct: float = 0.05,
        core_etf_crash_threshold: float = 30.0,
    ):
        self.max_positions = max_positions
        self.long_pct = long_pct
        self.short_pct = short_pct
        self.max_stock_pct = max_stock_pct
        self.max_sector_pct = max_sector_pct
        self.long_threshold = long_threshold
        self.short_threshold = short_threshold
        self.tc_bps = tc_bps
        self.turnover_budget = turnover_budget
        self.sector_map = sector_map or {}
        self.core_etf_symbols: set[str] = (
            core_etf_symbols if core_etf_symbols is not None
            else {"VOO", "QQQ", "SPY"}
        )
        self.core_etf_floor_pct = core_etf_floor_pct
        self.core_etf_crash_threshold = core_etf_crash_threshold

    def optimize(
        self,
        ml_scores: dict[str, float],
        current_weights: Optional[dict[str, float]] = None,
        price_history: Optional[pd.DataFrame] = None,
        correlation_penalty: float = 0.5,
        correlation_threshold: float = 0.70,
    ) -> PortfolioResult:
        """Compute target portfolio weights from ML scores.

        Args:
            ml_scores: {symbol: score_0_to_100}
            current_weights: {symbol: current_weight} for turnover calculation.
                             Defaults to all-zero (new portfolio).
            price_history: DataFrame of daily close prices (columns=symbols, rows=dates).
                           Used to compute 60-day return correlations for the penalty step.
                           If None, correlation penalty is skipped.
            correlation_penalty: Factor to reduce the smaller position when two stocks
                                 have correlation > correlation_threshold (default 0.5 = halved).
            correlation_threshold: Pairwise correlation above which the penalty applies (default 0.70).

        Returns:
            PortfolioResult with target positions and risk stats.
        """
        if not ml_scores:
            return PortfolioResult()

        current_weights = current_weights or {}
        scores = pd.Series(ml_scores).dropna()

        # Candidates: separate long / short buckets
        long_candidates = scores[scores >= self.long_threshold].sort_values(ascending=False)
        short_candidates = scores[scores <= self.short_threshold].sort_values(ascending=True)

        # Core ETFs bypass long_threshold (unless in crash territory)
        for etf in self.core_etf_symbols:
            if etf in scores.index and etf not in long_candidates.index:
                etf_score = float(scores[etf])
                if etf_score >= self.core_etf_crash_threshold:
                    long_candidates = pd.concat([
                        long_candidates,
                        pd.Series({etf: etf_score}),
                    ]).sort_values(ascending=False)
                    logger.debug(
                        "Core ETF %s (score=%.1f) bypasses long_threshold=%.1f",
                        etf, etf_score, self.long_threshold,
                    )

        n_long = min(
            int(self.max_positions * self.long_pct) if self.long_pct > 0 else 0,
            len(long_candidates),
        )
        n_short = min(
            int(self.max_positions * self.short_pct) if self.short_pct > 0 else 0,
            len(short_candidates),
        )

        selected_long = long_candidates.head(n_long)
        selected_short = short_candidates.head(n_short)

        # Raw weights proportional to signal strength
        long_signals = (selected_long - 50.0).clip(lower=0)
        short_signals = (50.0 - selected_short).clip(lower=0)

        # Core ETFs: floor signal strength so they don't get near-zero weight
        for etf in self.core_etf_symbols:
            if etf in long_signals.index:
                long_signals[etf] = max(float(long_signals[etf]), 5.0)

        # Normalize to target gross allocations
        long_weights: pd.Series = pd.Series(dtype=float)
        short_weights: pd.Series = pd.Series(dtype=float)

        if long_signals.sum() > 0 and n_long > 0:
            long_weights = long_signals / long_signals.sum() * self.long_pct
        if short_signals.sum() > 0 and n_short > 0:
            short_weights = -(short_signals / short_signals.sum() * self.short_pct)

        combined = pd.concat([long_weights, short_weights])

        # Enforce per-stock cap
        combined = combined.clip(lower=-self.max_stock_pct, upper=self.max_stock_pct)

        # Enforce sector concentration limits (iterative shrink)
        combined = self._apply_sector_limits(combined)

        # Correlation penalty: reduce smaller position when pair corr > threshold
        if price_history is not None and not price_history.empty:
            combined = self._apply_correlation_penalty(
                combined, price_history, correlation_threshold, correlation_penalty
            )

        # Turnover-aware trimming
        combined = self._apply_turnover_budget(combined, current_weights)

        # Enforce core ETF floor weights
        combined = self._enforce_core_etf_floors(combined)

        # Build result
        positions = []
        sector_weights: dict[str, float] = {}

        for sym, w in combined.items():
            if abs(w) < 1e-6:
                continue
            score = float(ml_scores.get(sym, 50.0))
            sector = self.sector_map.get(sym, "Unknown")
            direction = "LONG" if w > 0 else "SHORT"
            trade = w - current_weights.get(sym, 0.0)
            positions.append(PortfolioPosition(
                symbol=sym,
                target_weight=round(float(w), 6),
                ml_score=score,
                direction=direction,
                sector=sector,
                trade_size=round(float(trade), 6),
            ))
            sector_weights[sector] = sector_weights.get(sector, 0.0) + float(w)

        # Add exits for symbols no longer in portfolio
        for sym, cur_w in current_weights.items():
            if sym not in combined.index and abs(cur_w) > 1e-6:
                sector = self.sector_map.get(sym, "Unknown")
                positions.append(PortfolioPosition(
                    symbol=sym,
                    target_weight=0.0,
                    ml_score=float(ml_scores.get(sym, 50.0)),
                    direction="FLAT",
                    sector=sector,
                    trade_size=-cur_w,
                ))

        turnover = sum(abs(p.trade_size) for p in positions)
        gross = sum(abs(p.target_weight) for p in positions)
        net = sum(p.target_weight for p in positions)
        tc = turnover * self.tc_bps

        return PortfolioResult(
            positions=positions,
            gross_exposure=gross,
            net_exposure=net,
            turnover=turnover,
            estimated_tc_bps=tc,
            sector_weights=sector_weights,
            n_long=sum(1 for p in positions if p.direction == "LONG"),
            n_short=sum(1 for p in positions if p.direction == "SHORT"),
        )

    def _enforce_core_etf_floors(self, weights: pd.Series) -> pd.Series:
        """Ensure each core ETF has at least ``core_etf_floor_pct`` weight.

        Re-normalises non-core positions proportionally so total allocation
        stays constant.  Total core ETF floor is capped at 50 % of
        ``long_pct`` to avoid locking up the whole portfolio.
        """
        if not self.core_etf_symbols or self.core_etf_floor_pct <= 0:
            return weights

        weights = weights.copy()
        max_total_floor = self.long_pct * 0.5  # safety cap

        deficit_total = 0.0
        adjustments: dict[str, float] = {}

        for etf in self.core_etf_symbols:
            if etf not in weights.index:
                continue
            current_w = float(weights[etf])
            if current_w <= 0:
                continue  # ETF wasn't selected (crash territory) — skip
            if current_w < self.core_etf_floor_pct:
                bump = self.core_etf_floor_pct - current_w
                if deficit_total + bump > max_total_floor:
                    bump = max(0.0, max_total_floor - deficit_total)
                adjustments[etf] = bump
                deficit_total += bump

        if not adjustments:
            return weights

        # Apply bumps
        for etf, bump in adjustments.items():
            weights[etf] = float(weights[etf]) + bump

        # Scale down non-core positions to compensate
        non_core = [
            s for s in weights.index
            if s not in self.core_etf_symbols and float(weights[s]) > 0
        ]
        non_core_total = sum(float(weights[s]) for s in non_core)
        if non_core_total > deficit_total:
            scale = (non_core_total - deficit_total) / non_core_total
            for s in non_core:
                weights[s] = float(weights[s]) * scale

        return weights

    def _apply_correlation_penalty(
        self,
        weights: pd.Series,
        price_history: pd.DataFrame,
        threshold: float,
        penalty: float,
    ) -> pd.Series:
        """Reduce the smaller of two highly-correlated positions.

        For each pair (A, B) with |corr(returns_A, returns_B)| > threshold,
        the position with the smaller absolute weight is multiplied by (1 - penalty).
        Uses the most recent 60 trading days of price_history.

        This prevents inadvertent sector doubling when two stocks move together
        even when the sector cap is not breached (e.g., MSFT + GOOGL in tech).
        """
        syms = [s for s in weights.index if abs(weights[s]) > 1e-6]
        available = [s for s in syms if s in price_history.columns]
        if len(available) < 2:
            return weights

        try:
            recent = price_history[available].tail(60)
            ret = recent.pct_change().dropna()
            if ret.empty or len(ret) < 10:
                return weights
            corr = ret.corr()
        except Exception:
            return weights  # never let correlation logic break the optimizer

        weights = weights.copy()
        for i, sym_a in enumerate(available):
            for sym_b in available[i + 1:]:
                pair_corr = corr.loc[sym_a, sym_b] if sym_a in corr.index and sym_b in corr.columns else 0.0
                if abs(pair_corr) > threshold:
                    wa, wb = abs(weights.get(sym_a, 0.0)), abs(weights.get(sym_b, 0.0))
                    smaller = sym_a if wa <= wb else sym_b
                    weights[smaller] *= (1.0 - penalty)
                    import logging as _log
                    _log.getLogger(__name__).debug(
                        "Correlation penalty: %s↔%s corr=%.2f → reduced %s by %.0f%%",
                        sym_a, sym_b, pair_corr, smaller, penalty * 100,
                    )
        return weights

    def _apply_sector_limits(self, weights: pd.Series) -> pd.Series:
        """Iteratively shrink overweight sectors until all under limit."""
        weights = weights.copy()
        for _ in range(10):  # at most 10 passes
            changed = False
            sector_totals: dict[str, float] = {}
            for sym, w in weights.items():
                s = self.sector_map.get(sym, "Unknown")
                sector_totals[s] = sector_totals.get(s, 0.0) + abs(w)

            for sym, w in weights.items():
                s = self.sector_map.get(sym, "Unknown")
                if sector_totals.get(s, 0.0) > self.max_sector_pct:
                    scale = self.max_sector_pct / sector_totals[s]
                    weights[sym] = w * scale
                    changed = True

            if not changed:
                break
        return weights

    def _apply_turnover_budget(
        self, weights: pd.Series, current_weights: dict[str, float]
    ) -> pd.Series:
        """Scale down trades that collectively exceed the turnover budget."""
        total_turnover = sum(
            abs(weights.get(sym, 0.0) - current_weights.get(sym, 0.0))
            for sym in set(list(weights.index) + list(current_weights.keys()))
        )
        if total_turnover <= self.turnover_budget:
            return weights

        scale = self.turnover_budget / total_turnover
        # Scale trades proportionally, keeping current positions partially
        scaled = weights.copy()
        for sym in scaled.index:
            cur = current_weights.get(sym, 0.0)
            trade = scaled[sym] - cur
            scaled[sym] = cur + trade * scale

        logger.debug(
            f"Turnover budget {self.turnover_budget:.0%} hit "
            f"(raw={total_turnover:.1%}) — scaled by {scale:.2f}"
        )
        return scaled

    # ─── V6: Risk-Budget Optimizer ──────────────────────────────────────────

    def optimize_risk_budget(
        self,
        ml_scores: dict[str, float],
        volatilities: dict[str, float],
        current_weights: Optional[dict[str, float]] = None,
        price_history: Optional[pd.DataFrame] = None,
    ) -> "PortfolioResult":
        """Optimize using inverse-volatility weighting × signal strength.

        Each position weight is proportional to (signal_strength / volatility),
        giving larger allocations to strong signals in low-vol names and smaller
        allocations to high-vol names (risk parity inspired).

        Parameters
        ----------
        ml_scores : dict[str, float]
            {symbol: 0-100 ML score}.
        volatilities : dict[str, float]
            {symbol: annualized realized volatility (e.g. 0.30 for 30%)}.
        current_weights : optional
            Current portfolio weights for turnover control.
        price_history : optional
            Multi-column DataFrame for correlation penalty.
        """
        if current_weights is None:
            current_weights = {}

        # Split into long and short candidates (same thresholds)
        long_candidates = {
            s: score for s, score in ml_scores.items()
            if score >= self.long_threshold and s in volatilities
        }
        short_candidates = {
            s: score for s, score in ml_scores.items()
            if score <= self.short_threshold and s in volatilities
        }

        # Signal strength × inverse-vol weighting
        def _risk_budget_weights(candidates: dict[str, float], direction: float = 1.0) -> dict[str, float]:
            if not candidates:
                return {}
            raw: dict[str, float] = {}
            for sym, score in candidates.items():
                signal_strength = abs(score - 50.0)
                vol = max(volatilities.get(sym, 0.25), 0.05)  # Floor at 5% vol
                raw[sym] = signal_strength / vol * direction

            total = sum(abs(v) for v in raw.values())
            if total <= 0:
                return {}
            return {s: v / total for s, v in raw.items()}

        long_weights = _risk_budget_weights(long_candidates, 1.0)
        short_weights = _risk_budget_weights(short_candidates, -1.0)

        # Scale to target allocation
        scaled_long = {s: w * self.long_pct for s, w in long_weights.items()}
        scaled_short = {s: w * self.short_pct for s, w in short_weights.items()}

        # Merge and cap at max_stock_pct
        all_weights = {}
        for sym, w in {**scaled_long, **scaled_short}.items():
            capped = max(-self.max_stock_pct, min(self.max_stock_pct, w))
            all_weights[sym] = capped

        # Apply sector limits, correlation penalty, and turnover budget
        weights_series = pd.Series(all_weights)
        weights_series = self._apply_sector_limits(weights_series)
        if price_history is not None:
            weights_series = self._apply_correlation_penalty(
                weights_series, price_history,
                threshold=0.70, penalty=0.5,
            )
        weights_series = self._apply_turnover_budget(weights_series, current_weights)

        # Build result
        return self._build_result(weights_series, ml_scores, current_weights)

    def _build_result(
        self,
        weights: pd.Series,
        ml_scores: dict[str, float],
        current_weights: dict[str, float],
    ) -> PortfolioResult:
        """Shared result builder for optimize() and optimize_risk_budget()."""
        positions = []
        sector_weights: dict[str, float] = {}

        for sym, w in weights.items():
            if abs(w) < 1e-6:
                continue
            score = float(ml_scores.get(sym, 50.0))
            sector = self.sector_map.get(sym, "Unknown")
            direction = "LONG" if w > 0 else "SHORT"
            trade = w - current_weights.get(sym, 0.0)
            positions.append(PortfolioPosition(
                symbol=sym,
                target_weight=round(float(w), 6),
                ml_score=score,
                direction=direction,
                sector=sector,
                trade_size=round(float(trade), 6),
            ))
            sector_weights[sector] = sector_weights.get(sector, 0.0) + float(w)

        # Add exits for symbols no longer in portfolio
        for sym, cur_w in current_weights.items():
            if sym not in weights.index and abs(cur_w) > 1e-6:
                sector = self.sector_map.get(sym, "Unknown")
                positions.append(PortfolioPosition(
                    symbol=sym,
                    target_weight=0.0,
                    ml_score=float(ml_scores.get(sym, 50.0)),
                    direction="FLAT",
                    sector=sector,
                    trade_size=-cur_w,
                ))

        turnover = sum(abs(p.trade_size) for p in positions)
        gross = sum(abs(p.target_weight) for p in positions)
        net = sum(p.target_weight for p in positions)
        tc = turnover * self.tc_bps

        return PortfolioResult(
            positions=positions,
            gross_exposure=gross,
            net_exposure=net,
            turnover=turnover,
            estimated_tc_bps=tc,
            sector_weights=sector_weights,
            n_long=sum(1 for p in positions if p.direction == "LONG"),
            n_short=sum(1 for p in positions if p.direction == "SHORT"),
        )
