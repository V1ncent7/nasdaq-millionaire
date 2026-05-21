"""Tests for src/data/alpha_features.py — Alpha158-inspired feature engineering.

Covers:
- compute_alpha_features returns expected feature count
- Feature values are finite (no NaN/Inf)
- Insufficient data returns None
- KBAR features (candlestick shapes)
- Rolling features (ROC, MA, STD, BETA, RSQR at multiple windows)
- Technical indicators (RSI, MACD, BB, ATR)
- MOM_12_1 momentum factor
- Feature names match expected list
- Batch computation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.alpha_features import (
    compute_alpha_features,
    compute_alpha_features_batch,
    populate_peer_ranks,
    FEATURE_NAMES,
    XSEC_FEATURE_NAMES,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_ohlcv(n_bars: int = 300, trend: float = 0.001, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2022-01-01", periods=n_bars)
    price = 100.0
    c, h, lo, o, v = [], [], [], [], []
    for _ in range(n_bars):
        ret = trend + 0.02 * rng.randn()
        price *= (1 + ret)
        c.append(price)
        h.append(price * (1 + 0.01 * abs(rng.randn())))
        lo.append(price * (1 - 0.01 * abs(rng.randn())))
        o.append(price * (1 + 0.005 * rng.randn()))
        v.append(max(1e4, 1e6 * (1 + 0.5 * rng.randn())))
    return pd.DataFrame(
        {"Close": c, "High": h, "Low": lo, "Open": o, "Volume": v},
        index=dates,
    )


# ── Basic functionality ──────────────────────────────────────────────────────

class TestComputeAlphaFeatures:
    def test_returns_series_with_sufficient_data(self):
        df = _make_ohlcv(300)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        assert isinstance(feats, pd.Series)
        assert len(feats) > 0

    def test_returns_none_with_insufficient_data(self):
        df = _make_ohlcv(50)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is None

    def test_no_nan_in_features(self):
        df = _make_ohlcv(300)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        nan_feats = [name for name, val in feats.items() if np.isnan(val)]
        assert len(nan_feats) == 0, f"NaN features: {nan_feats}"

    def test_no_inf_in_features(self):
        df = _make_ohlcv(300)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        inf_feats = [name for name, val in feats.items() if np.isinf(val)]
        assert len(inf_feats) == 0, f"Inf features: {inf_feats}"

    def test_feature_names_present(self):
        """Core OHLCV features should be present in the output."""
        df = _make_ohlcv(300)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        # Check a sampling of expected features
        expected_subset = ["ROC_5", "ROC_20", "MA_20", "STD_20", "RSI14", "MACD_HIST",
                           "BB_POS", "ATR_PCT", "KMID", "KLEN"]
        for name in expected_subset:
            assert name in feats.index, f"Missing feature: {name}"


# ── KBAR features ────────────────────────────────────────────────────────────

class TestKBARFeatures:
    def test_kmid_reflects_close_vs_open(self):
        df = _make_ohlcv(200)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        # KMID = (close - open) / open — should be close to daily return
        assert abs(feats["KMID"]) < 0.1  # reasonable range

    def test_klen_is_positive(self):
        df = _make_ohlcv(200)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        # KLEN = (high - low) / open — should always be positive
        assert feats["KLEN"] >= 0


# ── Rolling features ─────────────────────────────────────────────────────────

class TestRollingFeatures:
    def test_roc_values_reasonable(self):
        """ROC (rate of change) should be within reasonable range."""
        df = _make_ohlcv(300, trend=0.001)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        for window in [5, 10, 20, 30, 60]:
            key = f"ROC_{window}"
            if key in feats.index:
                # ROC should be a reasonable percentage
                assert abs(feats[key]) < 2.0, f"{key}={feats[key]} is unreasonable"

    def test_std_is_positive(self):
        """Standard deviation features should be non-negative."""
        df = _make_ohlcv(300)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        for window in [5, 10, 20, 30, 60]:
            key = f"STD_{window}"
            if key in feats.index:
                assert feats[key] >= 0, f"{key} is negative"

    def test_ma_ratio_is_finite(self):
        """MA ratio features should be finite numbers."""
        df = _make_ohlcv(300, trend=0.0)  # flat trend
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        for window in [5, 10, 20]:
            key = f"MA_{window}"
            if key in feats.index:
                assert np.isfinite(feats[key]), f"{key}={feats[key]} is not finite"


# ── Technical indicator features ─────────────────────────────────────────────

class TestTechnicalFeatures:
    def test_rsi_in_range(self):
        df = _make_ohlcv(300)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        if "RSI14" in feats.index:
            assert 0 <= feats["RSI14"] <= 100

    def test_bb_pos_in_range(self):
        """Bollinger Band position should be roughly 0-1."""
        df = _make_ohlcv(300)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        if "BB_POS" in feats.index:
            # Can exceed 0-1 range (price above/below bands) but shouldn't be extreme
            assert -1 < feats["BB_POS"] < 2

    def test_atr_pct_positive(self):
        df = _make_ohlcv(300)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        if "ATR_PCT" in feats.index:
            assert feats["ATR_PCT"] > 0


# ── Momentum features ───────────────────────────────────────────────────────

class TestMomentumFeatures:
    def test_mom_12_1_positive_in_uptrend(self):
        df = _make_ohlcv(300, trend=0.003)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        if "MOM_12_1" in feats.index:
            assert feats["MOM_12_1"] > 0

    def test_mom_12_1_negative_in_downtrend(self):
        df = _make_ohlcv(300, trend=-0.003)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        if "MOM_12_1" in feats.index:
            assert feats["MOM_12_1"] < 0


# ── Edge cases ───────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_flat_price_no_crash(self):
        """Perfectly flat prices should not crash feature computation."""
        dates = pd.bdate_range("2022-01-01", periods=200)
        df = pd.DataFrame({
            "Close": [100.0] * 200,
            "High": [100.5] * 200,
            "Low": [99.5] * 200,
            "Open": [100.0] * 200,
            "Volume": [1e6] * 200,
        }, index=dates)
        feats = compute_alpha_features(df, min_bars=120)
        # Should not crash — may return None or features with some NaN
        # (flat price → zero std → division issues handled gracefully)

    def test_zero_volume_no_crash(self):
        """Zero volume should not crash."""
        df = _make_ohlcv(200)
        df["Volume"] = 0
        feats = compute_alpha_features(df, min_bars=120)
        # Should not crash

    def test_single_bar_above_min(self):
        """Exactly min_bars should work."""
        df = _make_ohlcv(120)
        feats = compute_alpha_features(df, min_bars=120)
        # May return None or features — just don't crash

    def test_large_dataset(self):
        """5 years of daily data should work efficiently."""
        df = _make_ohlcv(1260)  # ~5 years
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        assert len(feats) > 50  # Should have many features


# ── PEER_*_RANK cross-sectional population (fixes train/serve skew) ──────────

class TestPeerRanks:
    def test_single_symbol_defaults_to_neutral(self):
        """With <3 symbols, PEER_*_RANK should stay at neutral 0.5."""
        df = _make_ohlcv(200, trend=0.001, seed=1)
        feats = compute_alpha_features(df, min_bars=120)
        assert feats is not None
        for name in XSEC_FEATURE_NAMES:
            assert feats[name] == 0.5, f"{name} should be neutral for single-symbol path"

    def test_batch_populates_ranks(self):
        """compute_alpha_features_batch should populate PEER_*_RANK from the batch."""
        # Three symbols with different trends → different ROC_20 → different ranks
        hist = {
            "UPPY":   _make_ohlcv(200, trend=0.003, seed=10),
            "FLAT":   _make_ohlcv(200, trend=0.000, seed=11),
            "DOWNY":  _make_ohlcv(200, trend=-0.002, seed=12),
        }
        batch = compute_alpha_features_batch(hist, min_bars=120)
        assert len(batch) == 3

        # PEER_MOM_RANK should show dispersion (not all 0.5)
        mom_ranks = batch["PEER_MOM_RANK"].values
        assert float(mom_ranks.std()) > 0.1, (
            f"PEER_MOM_RANK did not receive real ranks: {mom_ranks.tolist()}"
        )
        # All within [0, 1]
        assert (mom_ranks >= 0).all() and (mom_ranks <= 1).all()

    def test_batch_rank_monotone_with_source(self):
        """PEER_MOM_RANK order should follow ROC_20 order."""
        hist = {
            f"S{i}": _make_ohlcv(200, trend=0.0005 * (i - 2), seed=i + 20)
            for i in range(5)
        }
        batch = compute_alpha_features_batch(hist, min_bars=120)
        assert len(batch) == 5
        # Sort by source feature, verify ranks are monotone non-decreasing
        sorted_by_roc = batch.sort_values("ROC_20")
        ranks = sorted_by_roc["PEER_MOM_RANK"].values
        for a, b in zip(ranks, ranks[1:]):
            assert a <= b + 1e-9, f"Rank not monotone: {ranks.tolist()}"

    def test_populate_peer_ranks_overwrites_in_place(self):
        """populate_peer_ranks mutates the input DataFrame."""
        hist = {
            f"S{i}": _make_ohlcv(200, trend=0.001 * (i - 1), seed=i + 30)
            for i in range(3)
        }
        # Use batch BUT disable auto-population so we can exercise the helper
        batch = compute_alpha_features_batch(hist, min_bars=120, populate_peer_ranks_flag=False)
        assert (batch["PEER_MOM_RANK"] == 0.5).all()  # default
        returned = populate_peer_ranks(batch)
        assert returned is batch  # in-place
        assert batch["PEER_MOM_RANK"].std() > 0.1

    def test_sector_map_ranks_within_sector(self):
        """When sector_map provided, ranks should be within-sector, not global."""
        # 2 "tech" stocks with big ROC, 2 "finance" with small ROC
        hist = {
            "TECH_UP":   _make_ohlcv(200, trend=0.004, seed=40),
            "TECH_DOWN": _make_ohlcv(200, trend=0.001, seed=41),
            "FIN_UP":    _make_ohlcv(200, trend=0.0005, seed=42),
            "FIN_DOWN":  _make_ohlcv(200, trend=-0.001, seed=43),
        }
        sector_map = {
            "TECH_UP": "tech", "TECH_DOWN": "tech",
            "FIN_UP": "finance", "FIN_DOWN": "finance",
        }
        # Need 3+ per sector for ranking — add a third to each
        hist["TECH_NEUTRAL"] = _make_ohlcv(200, trend=0.002, seed=44)
        hist["FIN_NEUTRAL"] = _make_ohlcv(200, trend=-0.0005, seed=45)
        sector_map["TECH_NEUTRAL"] = "tech"
        sector_map["FIN_NEUTRAL"] = "finance"

        batch = compute_alpha_features_batch(hist, min_bars=120, sector_map=sector_map)
        # Each sector (3 stocks) should have its TOP stock at rank ~1.0 regardless
        # of absolute ROC — sector-relative.
        tech_rows = batch.loc[["TECH_UP", "TECH_NEUTRAL", "TECH_DOWN"]].sort_values("ROC_20")
        fin_rows = batch.loc[["FIN_UP", "FIN_NEUTRAL", "FIN_DOWN"]].sort_values("ROC_20")
        # Top of each sector should be ≥ bottom of its sector
        assert tech_rows["PEER_MOM_RANK"].iloc[-1] > tech_rows["PEER_MOM_RANK"].iloc[0]
        assert fin_rows["PEER_MOM_RANK"].iloc[-1] > fin_rows["PEER_MOM_RANK"].iloc[0]
