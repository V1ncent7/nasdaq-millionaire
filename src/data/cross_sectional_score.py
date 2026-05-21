"""Cross-sectional factor scoring — ranks stocks relative to each other.

The fundamental insight: individual stock technical scores have near-zero IC
when computed in isolation with absolute thresholds.  Alpha comes from
RELATIVE ranking — a stock's RSI of 35 means nothing in isolation, but
if it's the lowest RSI in the universe, it's a reversal candidate.

This module implements:
1. Raw factor computation from OHLCV DataFrames (no look-ahead)
2. Cross-sectional percentile ranking (forces 0-100 uniform distribution)
3. Equal-weight or ICIR-weighted factor combination
4. Per-factor IC diagnostics for factor selection

Based on:
- Microsoft Qlib Alpha158 factor taxonomy
- Jegadeesh & Titman (1993) momentum factor
- Barra multi-factor model cross-sectional ranking methodology

Usage in backtest:
    scorer = CrossSectionalScorer(universe_ohlcv, hold_days=20)
    scores = scorer.score_at(date_idx)  # {symbol: 0-100 composite}
    factor_ic = scorer.compute_factor_ic()  # {factor: IC value}
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)

# ── Factor definitions ───────────────────────────────────────────────────────
# Each factor is computed from OHLCV data only, no look-ahead.
# Convention: higher raw value = more bullish, EXCEPT where noted.
# Cross-sectional ranking is applied AFTER computation.

FACTOR_NAMES = [
    # ── Momentum factors (strongest academic alpha) ───────────────────────
    "mom_12_1",    # 12-month momentum, skip last month (J&T 1993)
    "mom_6_1",     # 6-month momentum, skip last month
    # ── Mean-reversion factors ────────────────────────────────────────────
    "rev_5",       # 5-day short-term reversal (inverted)
    "rsi_14",      # RSI-14 mean-reversion signal (inverted for oversold)
    # ── Trend quality ─────────────────────────────────────────────────────
    "roc_20",      # 20-day rate of change
    "rsqr_20",     # R-squared of 20-day price regression (trend quality)
    "sma_trend",   # Price relative to 50-day SMA (bullish if above)
    # ── Volume/volatility factors ─────────────────────────────────────────
    "vol_surge",   # Volume surge on up-day (volume-confirmed bullish move)
    "bb_pctb",     # Bollinger Band %B position (cross-sectionally ranked)
    # ── Relative strength ─────────────────────────────────────────────────
    "rs_spy",      # Return relative to SPY over 20 days (relative strength)
    # ── Risk-adjusted momentum ────────────────────────────────────────────
    "sharpe_60",   # 60-day Sharpe-like factor (return / vol)
]

# Minimum data requirements (trading days)
MIN_BARS_FACTOR = {
    "mom_12_1": 252,
    "mom_6_1": 126,
    "rev_5": 6,
    "rsi_14": 15,
    "roc_20": 21,
    "rsqr_20": 21,
    "sma_trend": 51,
    "vol_surge": 21,
    "bb_pctb": 21,
    "rs_spy": 21,
    "sharpe_60": 61,
}


@dataclass(frozen=True)
class FactorScores:
    """Cross-sectional factor scores for all stocks at one point in time."""
    date_idx: int
    raw_factors: dict[str, dict[str, float]]     # {factor: {symbol: raw_value}}
    ranked_factors: dict[str, dict[str, float]]   # {factor: {symbol: percentile 0-100}}
    composite: dict[str, float]                   # {symbol: 0-100 composite score}
    available_factors: list[str]                   # factors that had enough data


@dataclass
class FactorICReport:
    """Per-factor Information Coefficient diagnostic."""
    factor_name: str
    mean_ic: float              # Mean Spearman IC across all evaluation dates
    std_ic: float               # Std of IC across dates
    icir: float                 # IC Information Ratio = mean/std
    positive_rate: float        # Fraction of dates with positive IC
    n_observations: int         # Number of date-level IC observations
    recommendation: str         # "keep", "drop", "marginal"


def _compute_rsi(closes: np.ndarray, period: int = 14) -> float:
    """Compute RSI from close prices. Returns 0-100."""
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes[-(period + 1):])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains)
    avg_loss = np.mean(losses)
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def _compute_rsqr(closes: np.ndarray, window: int = 20) -> float:
    """R-squared of linear regression of close prices over window.

    High R² = trendy (price follows a line); low R² = choppy.
    """
    if len(closes) < window:
        return 0.5
    y = closes[-window:]
    x = np.arange(window, dtype=float)
    # Simple linear regression
    x_mean = x.mean()
    y_mean = y.mean()
    ss_xy = np.sum((x - x_mean) * (y - y_mean))
    ss_xx = np.sum((x - x_mean) ** 2)
    ss_yy = np.sum((y - y_mean) ** 2)
    if ss_xx == 0 or ss_yy == 0:
        return 0.0
    r_squared = (ss_xy ** 2) / (ss_xx * ss_yy)
    # Also get slope sign: positive slope = uptrend = bullish
    slope = ss_xy / ss_xx
    # Return signed R²: positive R² for uptrend, negative for downtrend
    return r_squared if slope >= 0 else -r_squared


def compute_raw_factors(
    symbol: str,
    closes: np.ndarray,
    volumes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    n_bars: int,
    spy_closes: Optional[np.ndarray] = None,
) -> dict[str, Optional[float]]:
    """Compute raw factor values for a single stock at a single point in time.

    All factors use data up to and including bar n_bars-1 (no look-ahead).

    Args:
        symbol: Ticker symbol (for logging).
        closes: Full close price array (sliced to [:n_bars]).
        volumes: Full volume array.
        highs: Full high price array.
        lows: Full low price array.
        n_bars: Number of bars to use (data up to this index).

    Returns:
        Dict mapping factor name → raw value (None if insufficient data).
    """
    c = closes[:n_bars]
    v = volumes[:n_bars]
    h = highs[:n_bars]
    lo = lows[:n_bars]
    n = len(c)

    factors: dict[str, Optional[float]] = {}

    # ── mom_12_1: 12-month momentum, skip last month ────────────────────────
    # J&T (1993): buy past winners (12M), skip most recent month (reversal)
    if n >= 252:
        price_now = c[-22]       # Price 1 month ago (skip recent month)
        price_12m = c[-252]      # Price 12 months ago
        if price_12m > 0:
            factors["mom_12_1"] = (price_now - price_12m) / price_12m
        else:
            factors["mom_12_1"] = None
    else:
        factors["mom_12_1"] = None

    # ── mom_6_1: 6-month momentum, skip last month ──────────────────────────
    if n >= 126:
        price_now = c[-22] if n >= 22 else c[-1]
        price_6m = c[-126]
        if price_6m > 0:
            factors["mom_6_1"] = (price_now - price_6m) / price_6m
        else:
            factors["mom_6_1"] = None
    else:
        factors["mom_6_1"] = None

    # ── rev_5: Short-term reversal (inverted — recent losers tend to bounce) ──
    if n >= 6:
        price_now = c[-1]
        price_5d = c[-6]
        if price_5d > 0:
            # INVERTED: negative recent return → high factor value (bullish)
            factors["rev_5"] = -((price_now - price_5d) / price_5d)
        else:
            factors["rev_5"] = None
    else:
        factors["rev_5"] = None

    # ── roc_20: 20-day rate of change ────────────────────────────────────────
    if n >= 21:
        price_now = c[-1]
        price_20d = c[-21]
        if price_20d > 0:
            factors["roc_20"] = (price_now - price_20d) / price_20d
        else:
            factors["roc_20"] = None
    else:
        factors["roc_20"] = None

    # ── rsi_14: RSI mean-reversion signal ────────────────────────────────────
    # Inverted: low RSI = oversold = bullish mean-reversion opportunity
    if n >= 15:
        rsi_val = _compute_rsi(c, period=14)
        # Invert for cross-sectional ranking: low RSI → high factor value
        factors["rsi_14"] = 100.0 - rsi_val
    else:
        factors["rsi_14"] = None

    # ── rsqr_20: R-squared of 20-day price regression ───────────────────────
    # High R² in uptrend = strong, persistent trend (bullish continuation)
    if n >= 21:
        factors["rsqr_20"] = _compute_rsqr(c, window=20)
    else:
        factors["rsqr_20"] = None

    # ── sma_trend: Price relative to 50-day SMA ─────────────────────────────
    # Bullish when price is above SMA (trend following)
    if n >= 51:
        sma_50 = float(np.mean(c[-50:]))
        if sma_50 > 0:
            factors["sma_trend"] = (c[-1] - sma_50) / sma_50
        else:
            factors["sma_trend"] = None
    else:
        factors["sma_trend"] = None

    # ── vol_surge: Volume surge on up-day ────────────────────────────────────
    # High volume on an up day = bullish conviction; high vol on down = bearish
    if n >= 21:
        avg_vol = float(np.mean(v[-20:]))
        if avg_vol > 0 and n >= 2:
            vol_ratio = v[-1] / avg_vol
            price_direction = 1.0 if c[-1] > c[-2] else -1.0
            factors["vol_surge"] = float(vol_ratio * price_direction)
        else:
            factors["vol_surge"] = None
    else:
        factors["vol_surge"] = None

    # ── bb_pctb: Bollinger Band %B position ──────────────────────────────────
    # %B = (price - lower_band) / (upper_band - lower_band)
    # Low %B (below lower band) = oversold = bullish reversion
    # We INVERT so that oversold = high factor value (mean-reversion signal)
    if n >= 21:
        sma_20 = float(np.mean(c[-20:]))
        std_20 = float(np.std(c[-20:]))
        if std_20 > 0:
            upper = sma_20 + 2 * std_20
            lower = sma_20 - 2 * std_20
            band_width = upper - lower
            if band_width > 0:
                pctb = (c[-1] - lower) / band_width
                # Invert: low %B (oversold) → high factor value
                factors["bb_pctb"] = 1.0 - pctb
            else:
                factors["bb_pctb"] = None
        else:
            factors["bb_pctb"] = None
    else:
        factors["bb_pctb"] = None

    # ── rs_spy: Return relative to SPY over 20 days ──────────────────────────
    # Relative strength: stock performance vs market benchmark
    if n >= 21 and spy_closes is not None and len(spy_closes) >= n:
        spy_c = spy_closes[:n]
        if len(spy_c) >= 21 and spy_c[-21] > 0 and c[-21] > 0:
            stock_ret = (c[-1] - c[-21]) / c[-21]
            spy_ret = (spy_c[-1] - spy_c[-21]) / spy_c[-21]
            factors["rs_spy"] = stock_ret - spy_ret
        else:
            factors["rs_spy"] = None
    else:
        factors["rs_spy"] = None

    # ── sharpe_60: 60-day Sharpe-like factor ─────────────────────────────────
    # Risk-adjusted momentum: return / volatility
    if n >= 61:
        daily_returns = np.diff(c[-61:]) / c[-61:-1]
        daily_returns = daily_returns[np.isfinite(daily_returns)]
        if len(daily_returns) >= 30:
            mean_ret = float(np.mean(daily_returns))
            std_ret = float(np.std(daily_returns))
            if std_ret > 0:
                factors["sharpe_60"] = mean_ret / std_ret
            else:
                factors["sharpe_60"] = None
        else:
            factors["sharpe_60"] = None
    else:
        factors["sharpe_60"] = None

    return factors


def cross_sectional_percentile_rank(
    values: dict[str, float],
) -> dict[str, float]:
    """Convert raw factor values to cross-sectional percentile ranks (0-100).

    This is the critical transformation that produces uniform score distribution
    and eliminates the central-tendency problem of absolute scoring.

    With N stocks, the lowest-value stock gets 0, the highest gets 100,
    and others are linearly interpolated.
    """
    if not values:
        return {}
    if len(values) == 1:
        sym = next(iter(values))
        return {sym: 50.0}

    sorted_items = sorted(values.items(), key=lambda x: x[1])
    n = len(sorted_items)
    return {
        sym: round((rank / (n - 1)) * 100.0, 2)
        for rank, (sym, _) in enumerate(sorted_items)
    }


class CrossSectionalScorer:
    """Scores a universe of stocks using cross-sectional factor ranking.

    Unlike per-stock absolute scoring, this computes factor values for ALL
    stocks at each time point, then ranks them cross-sectionally.  The
    composite score measures a stock's RELATIVE attractiveness vs peers,
    not its absolute technical condition.

    Args:
        universe_ohlcv: Dict mapping symbol → OHLCV DataFrame with columns
                        ['Close', 'Volume', 'High', 'Low'].  Each DataFrame
                        must be date-sorted.
        hold_days: Forward return horizon for IC evaluation.
        factor_weights: Optional dict of {factor_name: weight}.  If None,
                        equal-weights all available factors.
    """

    def __init__(
        self,
        universe_ohlcv: dict[str, pd.DataFrame],
        hold_days: int = 20,
        factor_weights: Optional[dict[str, float]] = None,
        spy_df: Optional[pd.DataFrame] = None,
        sector_map: Optional[dict[str, str]] = None,
    ):
        self.universe = universe_ohlcv
        self.hold_days = hold_days
        self.factor_weights = factor_weights
        self.symbols = sorted(universe_ohlcv.keys())
        # Sector-neutral ranking: when provided, cross-sectional percentile
        # rank is computed WITHIN each sector rather than universe-wide. This
        # removes sector-level momentum bias (e.g. energy rallying together
        # shouldn't make every energy name a top-quintile BUY). Symbols
        # without an entry fall back to sector "other".
        self.sector_map: Optional[dict[str, str]] = sector_map

        # Pre-extract arrays for fast factor computation
        self._arrays: dict[str, dict[str, np.ndarray]] = {}
        # Per-symbol calendar index: Timestamp → row position (int)
        # This enables date-aligned cross-sectional ranking across mixed-age stocks
        self._date_to_pos: dict[str, dict[pd.Timestamp, int]] = {}
        self._symbol_dates: dict[str, pd.DatetimeIndex] = {}
        # First bar index with non-NaN Close (symbols are calendar-aligned with
        # pre-IPO rows as NaN; this gates out pre-IPO cross-sectional entries)
        self._first_valid_pos: dict[str, int] = {}
        for sym, df in universe_ohlcv.items():
            close_arr = df["Close"].values.astype(float)
            self._arrays[sym] = {
                "close": close_arr,
                "volume": df["Volume"].values.astype(float),
                "high": df["High"].values.astype(float),
                "low": df["Low"].values.astype(float),
            }
            # Normalize to Timestamp without tz for consistent lookups
            idx = pd.DatetimeIndex(df.index).tz_localize(None) if df.index.tz is not None else pd.DatetimeIndex(df.index)
            self._symbol_dates[sym] = idx
            self._date_to_pos[sym] = {ts: i for i, ts in enumerate(idx)}
            # First non-NaN close (symbol's effective IPO / first-trade row)
            valid_mask = ~np.isnan(close_arr)
            first_valid = int(np.argmax(valid_mask)) if valid_mask.any() else len(close_arr)
            self._first_valid_pos[sym] = first_valid

        # SPY data for relative strength computation — store with calendar index
        self._spy_closes: Optional[np.ndarray] = None
        self._spy_dates: Optional[pd.DatetimeIndex] = None
        self._spy_date_to_pos: dict[pd.Timestamp, int] = {}
        if spy_df is not None and not spy_df.empty:
            self._spy_closes = spy_df["Close"].values.astype(float)
            spy_idx = pd.DatetimeIndex(spy_df.index)
            if spy_idx.tz is not None:
                spy_idx = spy_idx.tz_localize(None)
            self._spy_dates = spy_idx
            self._spy_date_to_pos = {ts: i for i, ts in enumerate(spy_idx)}

        # Master calendar = union of all symbol dates (sorted)
        all_dates: set[pd.Timestamp] = set()
        for idx in self._symbol_dates.values():
            all_dates.update(idx)
        self.master_calendar: pd.DatetimeIndex = pd.DatetimeIndex(sorted(all_dates))

    def _sym_pos_asof(self, sym: str, date: pd.Timestamp) -> Optional[int]:
        """Return the row position in `sym`'s history at-or-before `date`."""
        sym_idx = self._symbol_dates.get(sym)
        if sym_idx is None or len(sym_idx) == 0:
            return None
        # Exact match first (common case — stocks trade on the same session dates)
        exact = self._date_to_pos[sym].get(date)
        if exact is not None:
            return exact
        # Otherwise find last bar on-or-before this date
        pos = sym_idx.searchsorted(date, side="right") - 1
        return int(pos) if pos >= 0 else None

    def _spy_slice_at(self, date: pd.Timestamp) -> Optional[np.ndarray]:
        """Return SPY closes up to and including `date` (calendar-aligned)."""
        if self._spy_closes is None or self._spy_dates is None:
            return None
        exact = self._spy_date_to_pos.get(date)
        if exact is not None:
            return self._spy_closes[: exact + 1]
        pos = self._spy_dates.searchsorted(date, side="right") - 1
        if pos < 0:
            return None
        return self._spy_closes[: int(pos) + 1]

    def score_at_date(self, date: pd.Timestamp) -> FactorScores:
        """Calendar-aligned cross-sectional scoring.

        Unlike the positional `score_at(date_idx)`, this method resolves each
        symbol's "current" bar by calendar date. For mixed-age universes
        (recent IPOs alongside mature stocks) this is the correct semantics —
        otherwise `iloc[idx]` for different stocks lands on different calendar
        dates, producing a misaligned cross-section.

        Stocks that did not exist on or before `date` are skipped.
        """
        if not isinstance(date, pd.Timestamp):
            date = pd.Timestamp(date)
        if date.tz is not None:
            date = date.tz_localize(None)

        spy_slice = self._spy_slice_at(date)

        # Step 1: Compute raw factor values for every symbol alive on `date`
        raw_factors: dict[str, dict[str, Optional[float]]] = {}
        for sym in self.symbols:
            pos = self._sym_pos_asof(sym, date)
            if pos is None:
                continue
            first_valid = self._first_valid_pos.get(sym, 0)
            if pos < first_valid:
                continue  # symbol didn't exist yet on this date
            arrays = self._arrays[sym]
            # Slice to the symbol's valid history [first_valid … pos]
            c_slice = arrays["close"][first_valid : pos + 1]
            v_slice = arrays["volume"][first_valid : pos + 1]
            h_slice = arrays["high"][first_valid : pos + 1]
            l_slice = arrays["low"][first_valid : pos + 1]
            raw_factors[sym] = compute_raw_factors(
                symbol=sym,
                closes=c_slice,
                volumes=v_slice,
                highs=h_slice,
                lows=l_slice,
                n_bars=len(c_slice),
                spy_closes=spy_slice,
            )

        # Step 2 and step 3 reuse existing logic via _rank_and_combine
        return self._rank_and_combine(
            raw_factors=raw_factors,
            date_idx=-1,  # date_idx has no meaning in calendar mode
        )

    def score_at(self, date_idx: int) -> FactorScores:
        """Positional cross-sectional scoring (legacy; uniform-age universe).

        Uses `iloc[date_idx]` alignment. For universes where all stocks have
        the same history length, this is equivalent to `score_at_date`. For
        mixed-age universes, prefer `score_at_date`.

        Args:
            date_idx: Index into each stock's DataFrame (the "current" bar).
                      All data up to and including this index is used.

        Returns:
            FactorScores with raw values, ranked values, and composite.
        """
        n_bars = date_idx + 1  # number of bars available (0-indexed)

        # Step 1: Compute raw factor values for every stock
        raw_factors: dict[str, dict[str, Optional[float]]] = {}
        for sym in self.symbols:
            arrays = self._arrays[sym]
            first_valid = self._first_valid_pos.get(sym, 0)
            if date_idx < first_valid:
                continue  # symbol didn't exist yet at this bar
            sym_end = min(n_bars, len(arrays["close"]))
            # Slice to the symbol's valid history [first_valid … sym_end-1]
            c_slice = arrays["close"][first_valid:sym_end]
            v_slice = arrays["volume"][first_valid:sym_end]
            h_slice = arrays["high"][first_valid:sym_end]
            l_slice = arrays["low"][first_valid:sym_end]
            # SPY also needs to be sliced to the same calendar position
            spy_slice = (
                self._spy_closes[:sym_end]
                if self._spy_closes is not None
                else None
            )
            raw_factors[sym] = compute_raw_factors(
                symbol=sym,
                closes=c_slice,
                volumes=v_slice,
                highs=h_slice,
                lows=l_slice,
                n_bars=len(c_slice),
                spy_closes=spy_slice,
            )
        return self._rank_and_combine(raw_factors=raw_factors, date_idx=date_idx)

    def _rank_and_combine(
        self,
        raw_factors: dict[str, dict[str, Optional[float]]],
        date_idx: int,
    ) -> FactorScores:

        # Step 2: For each factor, collect non-None values and rank cross-sectionally
        ranked: dict[str, dict[str, float]] = {}
        raw_clean: dict[str, dict[str, float]] = {}
        available_factors: list[str] = []

        for factor in FACTOR_NAMES:
            # Collect symbols that have valid values for this factor.
            # In calendar mode, symbols that didn't exist on the pricing date
            # are absent from raw_factors entirely — skip them cleanly.
            valid = {
                sym: raw_factors[sym][factor]
                for sym in self.symbols
                if sym in raw_factors and raw_factors[sym].get(factor) is not None
            }
            if len(valid) < 2:
                # Need at least 2 stocks for cross-sectional ranking
                continue

            available_factors.append(factor)
            raw_clean[factor] = valid

            # Sector-neutral ranking when a map is provided. Rank within each
            # sector (≥3 symbols required), fall back to universe-wide for
            # sectors too small to rank reliably.
            if self.sector_map:
                by_sector: dict[str, dict[str, float]] = {}
                unassigned: dict[str, float] = {}
                for sym, v in valid.items():
                    sec = self.sector_map.get(sym, "other")
                    by_sector.setdefault(sec, {})[sym] = v
                ranked_factor: dict[str, float] = {}
                fallback_pool: dict[str, float] = {}
                for sec, sec_vals in by_sector.items():
                    if len(sec_vals) >= 3:
                        ranked_factor.update(cross_sectional_percentile_rank(sec_vals))
                    else:
                        fallback_pool.update(sec_vals)
                if fallback_pool:
                    ranked_factor.update(cross_sectional_percentile_rank(fallback_pool))
                ranked[factor] = ranked_factor
            else:
                ranked[factor] = cross_sectional_percentile_rank(valid)

        # Step 3: Combine ranked factors into composite score.
        # Pass only the symbols that actually had raw factor data — symbols
        # absent from raw_factors (e.g. pre-IPO rows in calendar mode) must
        # not be resurrected with a neutral 50 in the composite output.
        active_symbols = sorted(raw_factors.keys())
        composite = self._combine_factors(
            ranked, available_factors, active_symbols=active_symbols,
        )

        return FactorScores(
            date_idx=date_idx,
            raw_factors=raw_clean,
            ranked_factors=ranked,
            composite=composite,
            available_factors=available_factors,
        )

    def _combine_factors(
        self,
        ranked: dict[str, dict[str, float]],
        available: list[str],
        active_symbols: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """Combine ranked factors into a single composite score per stock.

        Uses equal-weight by default, or ICIR-weighted if factor_weights
        are provided.

        `active_symbols` restricts the output to symbols that actually had
        raw factor data (important in calendar mode to skip pre-IPO rows).
        Defaults to all universe symbols for backward compatibility.
        """
        symbols = active_symbols if active_symbols is not None else self.symbols
        if not available or not ranked:
            return {sym: 50.0 for sym in symbols}

        # Determine weights
        if self.factor_weights:
            weights = {
                f: self.factor_weights.get(f, 0.0)
                for f in available
            }
        else:
            # Equal weight
            weights = {f: 1.0 for f in available}

        total_w = sum(weights.values())
        if total_w == 0:
            weights = {f: 1.0 for f in available}
            total_w = float(len(available))

        # Compute weighted sum of percentile ranks for each symbol
        composite: dict[str, float] = {}
        for sym in symbols:
            sym_score = 0.0
            sym_weight = 0.0
            for factor in available:
                if sym in ranked[factor]:
                    w = weights[factor]
                    sym_score += ranked[factor][sym] * w
                    sym_weight += w
            if sym_weight > 0:
                composite[sym] = round(sym_score / sym_weight, 2)
            else:
                composite[sym] = 50.0

        # Final step: re-rank the composite to ensure 0-100 uniform distribution
        # This prevents any averaging-induced central tendency
        composite = cross_sectional_percentile_rank(composite)

        return composite

    def compute_factor_ic(
        self,
        start_idx: int = 252,
        step_days: int = 20,
    ) -> list[FactorICReport]:
        """Compute per-factor IC (Spearman correlation with forward returns).

        Evaluates each factor's predictive power independently by computing
        IC at each rebalancing date and reporting summary statistics.

        Args:
            start_idx: First bar index to evaluate (need enough history).
            step_days: Interval between evaluation dates (non-overlapping).

        Returns:
            List of FactorICReport, one per factor, sorted by ICIR descending.
        """
        # Determine evaluation dates (same logic as backtest)
        # Use the shortest symbol's length to determine the common end
        min_len = min(len(arr["close"]) for arr in self._arrays.values())
        end_idx = min_len - self.hold_days - 1

        if end_idx <= start_idx:
            logger.warning("Insufficient data for factor IC computation")
            return []

        eval_dates = list(range(start_idx, end_idx, step_days))

        # For each factor, collect IC values across dates
        factor_ics: dict[str, list[float]] = {f: [] for f in FACTOR_NAMES}
        composite_ics: list[float] = []

        for idx in eval_dates:
            scores = self.score_at(idx)

            # Compute forward returns for each symbol at this date
            forward_returns: dict[str, float] = {}
            for sym in self.symbols:
                c = self._arrays[sym]["close"]
                if idx + self.hold_days < len(c) and c[idx] > 0:
                    fwd = (c[idx + self.hold_days] - c[idx]) / c[idx]
                    forward_returns[sym] = fwd

            if len(forward_returns) < 3:
                continue

            # Per-factor IC
            for factor in scores.available_factors:
                ranked_vals = scores.ranked_factors.get(factor, {})
                # Align factor values with forward returns
                common = [s for s in ranked_vals if s in forward_returns]
                if len(common) < 3:
                    continue
                f_vals = [ranked_vals[s] for s in common]
                r_vals = [forward_returns[s] for s in common]
                ic_val, _ = spearmanr(f_vals, r_vals)
                if np.isfinite(ic_val):
                    factor_ics[factor].append(ic_val)

            # Composite IC
            common = [s for s in scores.composite if s in forward_returns]
            if len(common) >= 3:
                c_vals = [scores.composite[s] for s in common]
                r_vals = [forward_returns[s] for s in common]
                ic_val, _ = spearmanr(c_vals, r_vals)
                if np.isfinite(ic_val):
                    composite_ics.append(ic_val)

        # Build reports
        reports: list[FactorICReport] = []
        for factor in FACTOR_NAMES:
            ics = factor_ics[factor]
            if not ics:
                reports.append(FactorICReport(
                    factor_name=factor,
                    mean_ic=0.0, std_ic=0.0, icir=0.0,
                    positive_rate=0.0, n_observations=0,
                    recommendation="insufficient_data",
                ))
                continue

            mean_ic = float(np.mean(ics))
            std_ic = float(np.std(ics)) if len(ics) > 1 else 1.0
            icir = mean_ic / std_ic if std_ic > 0 else 0.0
            pos_rate = float(np.mean([1 if ic > 0 else 0 for ic in ics]))

            # Recommendation based on IC thresholds
            if mean_ic > 0.03 and pos_rate > 0.55:
                rec = "keep"
            elif mean_ic > 0.01 and pos_rate > 0.50:
                rec = "marginal"
            else:
                rec = "drop"

            reports.append(FactorICReport(
                factor_name=factor,
                mean_ic=round(mean_ic, 4),
                std_ic=round(std_ic, 4),
                icir=round(icir, 4),
                positive_rate=round(pos_rate, 4),
                n_observations=len(ics),
                recommendation=rec,
            ))

        # Add composite report
        if composite_ics:
            mean_ic = float(np.mean(composite_ics))
            std_ic = float(np.std(composite_ics)) if len(composite_ics) > 1 else 1.0
            icir = mean_ic / std_ic if std_ic > 0 else 0.0
            pos_rate = float(np.mean([1 if ic > 0 else 0 for ic in composite_ics]))
            reports.append(FactorICReport(
                factor_name="COMPOSITE",
                mean_ic=round(mean_ic, 4),
                std_ic=round(std_ic, 4),
                icir=round(icir, 4),
                positive_rate=round(pos_rate, 4),
                n_observations=len(composite_ics),
                recommendation="keep" if mean_ic > 0.02 else "marginal",
            ))

        # Sort by ICIR descending
        reports.sort(key=lambda r: r.icir, reverse=True)
        return reports

    def compute_adaptive_weights(
        self,
        start_idx: int = 252,
        step_days: int = 20,
        ic_window: int = 60,
    ) -> dict[str, float]:
        """Compute ICIR-weighted factor weights from rolling IC history.

        Uses expanding window of IC observations to determine which factors
        deserve higher weight.  Factors with negative or near-zero ICIR get
        zero weight (dropped from composite).

        Args:
            start_idx: First bar index.
            step_days: Evaluation interval.
            ic_window: Minimum IC observations before computing weights.

        Returns:
            Dict of {factor_name: weight} (sums to 1.0, zero-floored).
        """
        reports = self.compute_factor_ic(start_idx, step_days)
        weights = {}
        for report in reports:
            if report.factor_name == "COMPOSITE":
                continue
            # Use ICIR as weight, zero-floored
            w = max(0.0, report.icir)
            weights[report.factor_name] = w

        total = sum(weights.values())
        if total == 0:
            # Fallback to equal weight on all factors
            return {f: 1.0 / len(FACTOR_NAMES) for f in FACTOR_NAMES}

        return {f: round(w / total, 4) for f, w in weights.items()}
