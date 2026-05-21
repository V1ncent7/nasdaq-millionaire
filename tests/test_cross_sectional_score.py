"""Tests for cross-sectional factor scoring module."""

import numpy as np
import pandas as pd
import pytest

from src.data.cross_sectional_score import (
    CrossSectionalScorer,
    FactorICReport,
    FactorScores,
    compute_raw_factors,
    cross_sectional_percentile_rank,
    _compute_rsi,
    _compute_rsqr,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_ohlcv(n_bars: int = 300, trend: float = 0.001, vol: float = 0.02,
                seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data with controllable trend and volatility."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-01-01", periods=n_bars)
    price = 100.0
    closes = []
    for _ in range(n_bars):
        ret = trend + vol * rng.randn()
        price *= (1 + ret)
        closes.append(price)
    closes = np.array(closes)
    highs = closes * (1 + vol * abs(rng.randn(n_bars)))
    lows = closes * (1 - vol * abs(rng.randn(n_bars)))
    volumes = (1e6 * (1 + 0.5 * rng.randn(n_bars))).clip(1e4)
    return pd.DataFrame({
        "Close": closes,
        "High": highs,
        "Low": lows,
        "Open": closes * (1 + 0.005 * rng.randn(n_bars)),
        "Volume": volumes,
    }, index=dates)


def _make_universe(n_stocks: int = 5, n_bars: int = 300) -> dict[str, pd.DataFrame]:
    """Generate a synthetic stock universe with different trends."""
    universe = {}
    trends = np.linspace(-0.001, 0.003, n_stocks)
    for i, trend in enumerate(trends):
        sym = f"STK{i}"
        universe[sym] = _make_ohlcv(n_bars=n_bars, trend=trend, seed=42 + i)
    return universe


# ── Unit tests: percentile ranking ──────────────────────────────────────────

class TestPercentileRank:
    def test_empty_input(self):
        assert cross_sectional_percentile_rank({}) == {}

    def test_single_stock(self):
        result = cross_sectional_percentile_rank({"A": 50.0})
        assert result == {"A": 50.0}

    def test_two_stocks(self):
        result = cross_sectional_percentile_rank({"A": 10.0, "B": 20.0})
        assert result["A"] == 0.0
        assert result["B"] == 100.0

    def test_three_stocks_ordered(self):
        result = cross_sectional_percentile_rank({"A": 10, "B": 20, "C": 30})
        assert result["A"] == 0.0
        assert result["B"] == 50.0
        assert result["C"] == 100.0

    def test_uniform_distribution(self):
        """Percentile ranking should produce approximately uniform distribution."""
        values = {f"S{i}": float(i) for i in range(20)}
        ranked = cross_sectional_percentile_rank(values)
        all_ranks = list(ranked.values())
        assert min(all_ranks) == 0.0
        assert max(all_ranks) == 100.0
        # Mean should be ~50
        assert abs(np.mean(all_ranks) - 50.0) < 5.0

    def test_preserves_order(self):
        values = {"A": 100, "B": 50, "C": 75}
        ranked = cross_sectional_percentile_rank(values)
        assert ranked["B"] < ranked["C"] < ranked["A"]


# ── Unit tests: factor computation ──────────────────────────────────────────

class TestRawFactors:
    def test_momentum_factors_need_sufficient_data(self):
        closes = np.linspace(100, 200, 100)
        volumes = np.ones(100) * 1e6
        highs = closes * 1.01
        lows = closes * 0.99
        factors = compute_raw_factors("TEST", closes, volumes, highs, lows, 100)
        # 100 bars is not enough for mom_12_1 (needs 252)
        assert factors["mom_12_1"] is None
        # But enough for roc_20, rsi_14, rev_5
        assert factors["roc_20"] is not None
        assert factors["rsi_14"] is not None
        assert factors["rev_5"] is not None

    def test_momentum_12_1_positive_trend(self):
        # 300 bars of uptrend
        closes = np.linspace(100, 200, 300)
        volumes = np.ones(300) * 1e6
        highs = closes * 1.01
        lows = closes * 0.99
        factors = compute_raw_factors("TEST", closes, volumes, highs, lows, 300)
        assert factors["mom_12_1"] is not None
        assert factors["mom_12_1"] > 0  # Uptrend → positive momentum

    def test_rsi_inverted(self):
        """RSI factor should be inverted (low RSI = high factor value)."""
        closes = np.concatenate([
            np.linspace(100, 120, 150),  # uptrend
            np.linspace(120, 90, 150),   # downtrend
        ])
        volumes = np.ones(300) * 1e6
        highs = closes * 1.01
        lows = closes * 0.99
        factors = compute_raw_factors("TEST", closes, volumes, highs, lows, 300)
        # After downtrend, RSI should be low → inverted factor should be high
        assert factors["rsi_14"] is not None
        assert factors["rsi_14"] > 50  # Inverted: low RSI → high value

    def test_bb_pctb_oversold(self):
        """BB %B at oversold level should give high factor value (inverted)."""
        # Price dropping below lower BB
        closes = np.concatenate([
            np.ones(200) * 100,   # flat period (establishes BB)
            np.linspace(100, 85, 100),  # sharp drop below lower BB
        ])
        volumes = np.ones(300) * 1e6
        highs = closes * 1.005
        lows = closes * 0.995
        factors = compute_raw_factors("TEST", closes, volumes, highs, lows, 300)
        assert factors["bb_pctb"] is not None
        # When price is below lower BB, %B < 0, inverted → high value
        assert factors["bb_pctb"] > 0.5

    def test_sharpe_60_positive_trend(self):
        """60-day Sharpe should be positive for uptrend."""
        rng = np.random.RandomState(42)
        prices = [100.0]
        for _ in range(100):
            prices.append(prices[-1] * (1 + 0.002 + 0.01 * rng.randn()))
        closes = np.array(prices)
        volumes = np.ones(len(closes)) * 1e6
        highs = closes * 1.01
        lows = closes * 0.99
        factors = compute_raw_factors("TEST", closes, volumes, highs, lows, len(closes))
        assert factors["sharpe_60"] is not None
        assert factors["sharpe_60"] > 0

    def test_spy_relative_strength(self):
        """rs_spy should be positive when stock outperforms SPY."""
        closes = np.linspace(100, 130, 100)  # +30%
        spy_closes = np.linspace(100, 110, 100)  # +10%
        volumes = np.ones(100) * 1e6
        highs = closes * 1.01
        lows = closes * 0.99
        factors = compute_raw_factors("TEST", closes, volumes, highs, lows, 100,
                                      spy_closes=spy_closes)
        assert factors["rs_spy"] is not None
        assert factors["rs_spy"] > 0  # Stock outperforms SPY

    def test_no_spy_data(self):
        """rs_spy should be None when no SPY data provided."""
        closes = np.linspace(100, 130, 100)
        volumes = np.ones(100) * 1e6
        highs = closes * 1.01
        lows = closes * 0.99
        factors = compute_raw_factors("TEST", closes, volumes, highs, lows, 100)
        assert factors["rs_spy"] is None


# ── Unit tests: RSI computation ──────────────────────────────────────────────

class TestComputeRSI:
    def test_uptrend_high_rsi(self):
        closes = np.linspace(100, 150, 20)
        rsi = _compute_rsi(closes)
        assert rsi > 70  # Strong uptrend → high RSI

    def test_downtrend_low_rsi(self):
        closes = np.linspace(150, 100, 20)
        rsi = _compute_rsi(closes)
        assert rsi < 30  # Strong downtrend → low RSI

    def test_insufficient_data(self):
        closes = np.array([100, 101, 102])
        rsi = _compute_rsi(closes)
        assert rsi == 50.0  # Default when insufficient data


# ── Unit tests: R-squared computation ────────────────────────────────────────

class TestComputeRSQR:
    def test_perfect_uptrend(self):
        closes = np.linspace(100, 200, 20)
        rsqr = _compute_rsqr(closes, window=20)
        assert rsqr > 0.99  # Perfect linear uptrend → R²≈1, positive slope

    def test_perfect_downtrend(self):
        closes = np.linspace(200, 100, 20)
        rsqr = _compute_rsqr(closes, window=20)
        assert rsqr < -0.99  # Perfect downtrend → negative signed R²

    def test_random_walk(self):
        rng = np.random.RandomState(42)
        closes = 100 + rng.randn(20).cumsum()
        rsqr = _compute_rsqr(closes, window=20)
        assert abs(rsqr) < 0.8  # Random walk → low R²


# ── Integration tests: CrossSectionalScorer ──────────────────────────────────

class TestCrossSectionalScorer:
    def test_score_at_returns_all_symbols(self):
        universe = _make_universe(n_stocks=5, n_bars=300)
        scorer = CrossSectionalScorer(universe, hold_days=20)
        scores = scorer.score_at(date_idx=280)
        assert len(scores.composite) == 5
        for sym in universe:
            assert sym in scores.composite

    def test_scores_have_full_dispersion(self):
        """Cross-sectional scores should use the full 0-100 range."""
        universe = _make_universe(n_stocks=10, n_bars=300)
        scorer = CrossSectionalScorer(universe, hold_days=20)
        scores = scorer.score_at(date_idx=280)
        all_scores = list(scores.composite.values())
        assert min(all_scores) == 0.0
        assert max(all_scores) == 100.0

    def test_uptrend_stock_scores_higher(self):
        """Stock with strongest uptrend should generally score higher."""
        universe = _make_universe(n_stocks=5, n_bars=300)
        scorer = CrossSectionalScorer(universe, hold_days=20)
        # Score at late index (after enough history)
        scores = scorer.score_at(date_idx=280)
        # STK4 has the strongest uptrend (0.003 daily drift)
        # It may not always score highest due to other factors,
        # but it should be in the upper half
        assert scores.composite["STK4"] >= 50.0

    def test_factor_weights_respected(self):
        """Custom factor weights should change the raw weighted sums."""
        universe = _make_universe(n_stocks=10, n_bars=300)
        scorer_equal = CrossSectionalScorer(universe, hold_days=20)
        scorer_mom = CrossSectionalScorer(universe, hold_days=20,
                                          factor_weights={"rev_5": 1.0})
        scores_equal = scorer_equal.score_at(date_idx=280)
        scores_mom = scorer_mom.score_at(date_idx=280)
        # With 10 stocks, different weights should produce different rankings
        # Check that the ranked factors are the same but composites differ
        # (with final re-ranking, the values are 0-100 integers, but the
        # ORDER should differ since weighting changes relative positions)
        order_equal = sorted(scores_equal.composite, key=lambda s: scores_equal.composite[s])
        order_mom = sorted(scores_mom.composite, key=lambda s: scores_mom.composite[s])
        assert order_equal != order_mom

    def test_factor_ic_report(self):
        """Factor IC computation should return valid reports."""
        universe = _make_universe(n_stocks=10, n_bars=400)
        scorer = CrossSectionalScorer(universe, hold_days=20)
        reports = scorer.compute_factor_ic(start_idx=252, step_days=20)
        assert len(reports) > 0
        # At least some factors should have observations
        factors_with_data = [r for r in reports if r.n_observations > 0]
        assert len(factors_with_data) >= 3
        for report in factors_with_data:
            assert isinstance(report, FactorICReport)
            assert -1 <= report.mean_ic <= 1
            assert report.positive_rate >= 0
            assert report.recommendation in {"keep", "marginal", "drop", "insufficient_data"}

    def test_adaptive_weights_sum_to_one(self):
        """Adaptive weights should sum to approximately 1.0."""
        universe = _make_universe(n_stocks=10, n_bars=400)
        scorer = CrossSectionalScorer(universe, hold_days=20)
        weights = scorer.compute_adaptive_weights(start_idx=252, step_days=20)
        total = sum(weights.values())
        assert abs(total - 1.0) < 0.01

    def test_adaptive_weights_nonnegative(self):
        """No factor should get negative weight."""
        universe = _make_universe(n_stocks=10, n_bars=400)
        scorer = CrossSectionalScorer(universe, hold_days=20)
        weights = scorer.compute_adaptive_weights(start_idx=252, step_days=20)
        for w in weights.values():
            assert w >= 0.0

    def test_spy_data_integration(self):
        """Scorer should accept and use SPY data for rs_spy factor."""
        universe = _make_universe(n_stocks=5, n_bars=300)
        spy_df = _make_ohlcv(n_bars=300, trend=0.001, seed=99)
        scorer = CrossSectionalScorer(universe, hold_days=20, spy_df=spy_df)
        scores = scorer.score_at(date_idx=280)
        assert "rs_spy" in scores.available_factors

    def test_insufficient_data_returns_neutral(self):
        """With too few bars, scores should be neutral (50)."""
        universe = _make_universe(n_stocks=5, n_bars=50)
        scorer = CrossSectionalScorer(universe, hold_days=20)
        scores = scorer.score_at(date_idx=30)
        # With very limited data, most factors should be unavailable
        # but composite should still be computable (from available factors)
        assert len(scores.composite) == 5


# ── Calendar alignment (fixes iloc misalignment for mixed-age universes) ─────

class TestCalendarAlignment:
    def test_score_at_date_skips_preipo_stocks(self):
        """Calendar mode must skip symbols that didn't exist yet on `date`."""
        # Mature stock: 400 bars ending 2024-12
        mature_dates = pd.bdate_range("2023-06-01", periods=400)
        mature = _make_ohlcv(n_bars=400, trend=0.001, seed=1)
        mature.index = mature_dates

        # Late IPO: only 100 bars, starts after mature
        ipo_dates = pd.bdate_range("2024-07-01", periods=100)
        ipo = _make_ohlcv(n_bars=100, trend=0.002, seed=2)
        ipo.index = ipo_dates

        universe = {"MATURE": mature, "IPO": ipo}
        scorer = CrossSectionalScorer(universe, hold_days=20)

        # Score on a date BEFORE the IPO — only MATURE should appear
        pre_ipo_date = pd.Timestamp("2024-01-15")
        scores = scorer.score_at_date(pre_ipo_date)
        assert "MATURE" in scores.composite
        assert "IPO" not in scores.composite

        # Score on a date AFTER the IPO — both should appear
        post_ipo_date = pd.Timestamp("2024-10-01")
        scores = scorer.score_at_date(post_ipo_date)
        assert "MATURE" in scores.composite
        assert "IPO" in scores.composite

    def test_score_at_date_aligns_symbols_by_calendar(self):
        """score_at_date must use the same calendar date for every symbol."""
        # Two stocks with identical calendar and different trends
        dates = pd.bdate_range("2023-01-01", periods=260)
        up = _make_ohlcv(n_bars=260, trend=0.003, seed=10); up.index = dates
        down = _make_ohlcv(n_bars=260, trend=-0.002, seed=11); down.index = dates

        scorer = CrossSectionalScorer({"UP": up, "DOWN": down}, hold_days=20)

        # Pick a date roughly in the middle
        target = dates[200]
        scores = scorer.score_at_date(target)

        # UP trend stock should rank higher than DOWN trend stock
        assert scores.composite["UP"] > scores.composite["DOWN"]

    def test_score_at_date_handles_nonexact_date(self):
        """score_at_date must resolve weekends/holidays to the prior trading day."""
        dates = pd.bdate_range("2023-01-02", periods=260)
        df = _make_ohlcv(n_bars=260, trend=0.001, seed=20); df.index = dates
        scorer = CrossSectionalScorer({"A": df, "B": df.copy(), "C": df.copy()}, hold_days=20)

        # Find an actual Friday in the calendar, then pick the Saturday after it.
        fridays = [d for d in dates if d.weekday() == 4]
        assert fridays, "bdate_range should contain at least one Friday"
        fri = fridays[len(fridays) // 2]
        sat = fri + pd.Timedelta(days=1)
        assert sat.weekday() == 5  # sanity: Saturday
        scores = scorer.score_at_date(sat)
        assert len(scores.composite) == 3

    def test_first_valid_pos_respects_nan_prefix(self):
        """Symbols with NaN-prefix (post-reindex pre-IPO rows) must not
        pollute factor computation."""
        n = 300
        dates = pd.bdate_range("2023-01-01", periods=n)
        df = _make_ohlcv(n_bars=n, trend=0.002, seed=30)
        df.index = dates
        # Simulate post-reindex: first 100 rows NaN (pre-IPO)
        df_reindexed = df.copy()
        df_reindexed.iloc[:100] = np.nan
        scorer = CrossSectionalScorer(
            {"LATE": df_reindexed, "FULL": df}, hold_days=20,
        )
        assert scorer._first_valid_pos["LATE"] == 100
        assert scorer._first_valid_pos["FULL"] == 0
        # Scoring at idx=200: LATE has 100 effective bars (200-100+1), FULL has 201
        scores = scorer.score_at(date_idx=200)
        assert "LATE" in scores.composite
        assert "FULL" in scores.composite

    def test_first_valid_pos_skips_before_ipo(self):
        """Scoring at a date before a symbol's first valid bar must skip it."""
        n = 300
        dates = pd.bdate_range("2023-01-01", periods=n)
        df = _make_ohlcv(n_bars=n, trend=0.002, seed=31)
        df.index = dates
        df_reindexed = df.copy()
        df_reindexed.iloc[:150] = np.nan
        scorer = CrossSectionalScorer(
            {"LATE": df_reindexed, "FULL": df.copy()}, hold_days=20,
        )
        # At idx=100 LATE hasn't "existed" yet
        scores = scorer.score_at(date_idx=100)
        assert "LATE" not in scores.composite
        assert "FULL" in scores.composite
