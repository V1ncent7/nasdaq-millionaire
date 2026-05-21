"""Tests for ml_insights_tab — pure helpers and loaders.

Dash callbacks themselves are not unit-tested here (they require a running
Dash server). We cover:
    - Model payload loader with numpy compat
    - Walk-forward CSV loader (missing + present)
    - Chart builders (no exceptions, correct trace count)
    - rank_rows_for_table logic (top/bottom buckets, empty input)
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ml_insights_tab as mli


class _DummyModel:
    """Tiny picklable placeholder standing in for a real LGBMRegressor."""

    def __init__(self, horizon: int):
        self.horizon = horizon

    def predict(self, X):  # pragma: no cover - not exercised in loader tests
        return np.zeros(len(X))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_v9_payload():
    """Minimal v9-shaped pickle payload."""
    def _make_horizon(h: int):
        return {
            "model": _DummyModel(h),
            "feature_names": [f"feat_{i}" for i in range(5)],
            "n_features": 5,
            "feature_importance": {f"feat_{i}": float(100 - i * 10) for i in range(5)},
            "shap_importance": {f"feat_{i}": float(0.01 - i * 0.001) for i in range(5)},
            "cv_ic": 0.03 + h * 0.001,
            "cv_ic_std": 0.02,
            "cv_ic_sharpe": 1.5 + h * 0.01,
            "ic_train": 0.08,
            "ic_val": 0.05,
            "n_train_samples": 10000,
            "n_val_samples": 2000,
            "hold_days": h,
            "trained_date": "2026-04-01",
            "optuna_best_params": {},
            "optuna_best_ic": 0.04,
            "n_cv_folds": 6,
            "version": "5.0",
        }

    return {
        "horizons": {5: _make_horizon(5), 20: _make_horizon(20), 60: _make_horizon(60)},
        "ensemble_weights": {5: 0.2, 20: 0.4, 60: 0.4},
        "regime_weights": {
            "crisis": {5: 0.1, 20: 0.5, 60: 0.4},
            "elevated": {5: 0.2, 20: 0.4, 60: 0.4},
            "normal": {5: 0.3, 20: 0.4, 60: 0.3},
            "low_vol": {5: 0.4, 20: 0.3, 60: 0.3},
        },
        "version": "5.0",
        "trained_date": "2026-04-01",
        "universe_size": 150,
    }


@pytest.fixture
def mock_model_file(tmp_path, mock_v9_payload):
    """Pickle the mock payload to a temp file."""
    path = tmp_path / "mock_ensemble_v9.pkl"
    with open(path, "wb") as f:
        pickle.dump(mock_v9_payload, f)
    return path


@pytest.fixture
def mock_wf_csv(tmp_path):
    """Write a minimal walk-forward CSV with all expected columns."""
    csv_path = tmp_path / "wf_ml_20260101_000000.csv"
    df = pd.DataFrame({
        "pred_date": pd.date_range("2025-01-01", periods=8, freq="90D"),
        "test_end": pd.date_range("2025-04-01", periods=8, freq="90D"),
        "long_ret": [0.01, 0.02, -0.01, 0.03, 0.00, 0.015, 0.025, -0.005],
        "short_ret": [-0.005, -0.01, 0.005, -0.015, 0.002, -0.008, -0.012, 0.003],
        "ls_ret": [0.015, 0.03, -0.015, 0.045, -0.002, 0.023, 0.037, -0.008],
        "n_long": [10, 10, 10, 10, 10, 10, 10, 10],
        "n_short": [10, 10, 10, 10, 10, 10, 10, 10],
        "ls_ic": [0.05, 0.08, -0.02, 0.12, 0.01, 0.06, 0.09, -0.01],
        "turnover": [0.4, 0.5, 0.6, 0.45, 0.5, 0.4, 0.55, 0.5],
        "vix": [15.0, 18.0, 25.0, 16.0, 20.0, 14.0, 22.0, 17.0],
        "regime": ["normal", "normal", "crisis", "normal", "elevated",
                   "low_vol", "elevated", "normal"],
        "q1_ret": [-0.01, -0.02, 0.02, -0.03, 0.00, -0.015, -0.025, 0.005],
        "q2_ret": [-0.005, -0.01, 0.01, -0.015, 0.00, -0.008, -0.012, 0.003],
        "q3_ret": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "q4_ret": [0.005, 0.01, -0.005, 0.015, 0.00, 0.008, 0.012, -0.003],
        "q5_ret": [0.01, 0.02, -0.01, 0.03, 0.00, 0.015, 0.025, -0.005],
    })
    df.to_csv(csv_path, index=False)
    return csv_path


# ── Loader tests ──────────────────────────────────────────────────────────────

class TestLoadModelInsights:
    def test_returns_none_when_missing(self, tmp_path):
        result = mli.load_model_insights(tmp_path / "does_not_exist.pkl")
        assert result is None

    def test_returns_none_for_non_v9_shape(self, tmp_path):
        # A raw list, not the expected dict
        path = tmp_path / "bad.pkl"
        with open(path, "wb") as f:
            pickle.dump([1, 2, 3], f)
        result = mli.load_model_insights(path)
        assert result is None

    def test_loads_full_payload(self, mock_model_file):
        insights = mli.load_model_insights(mock_model_file)
        assert insights is not None
        assert insights.version == "5.0"
        assert insights.universe_size == 150
        assert set(insights.horizons.keys()) == {5, 20, 60}
        assert insights.ensemble_weights == {5: 0.2, 20: 0.4, 60: 0.4}
        assert set(insights.regime_weights.keys()) == {"crisis", "elevated", "normal", "low_vol"}

    def test_horizon_insights_shape(self, mock_model_file):
        insights = mli.load_model_insights(mock_model_file)
        h20 = insights.horizons[20]
        assert len(h20.feature_names) == 5
        assert h20.feature_importance["feat_0"] == pytest.approx(100.0)
        assert h20.shap_importance["feat_0"] == pytest.approx(0.01)
        assert h20.cv_ic == pytest.approx(0.05)
        assert h20.cv_ic_sharpe == pytest.approx(1.7)

    def test_regime_weights_numeric_types(self, mock_model_file):
        insights = mli.load_model_insights(mock_model_file)
        # Regimes keyed by string, horizons keyed by int, weights are floats
        for regime, weights in insights.regime_weights.items():
            assert isinstance(regime, str)
            for h, w in weights.items():
                assert isinstance(h, int)
                assert isinstance(w, float)


# ── Walk-forward CSV tests ────────────────────────────────────────────────────

class TestLoadWalkforwardDf:
    def test_returns_none_when_dir_missing(self, tmp_path):
        missing = tmp_path / "does-not-exist"
        assert mli.find_latest_walkforward_csv(missing) is None

    def test_returns_none_when_no_csv(self, tmp_path):
        assert mli.find_latest_walkforward_csv(tmp_path) is None

    def test_finds_latest_by_mtime(self, tmp_path):
        # Create two CSVs; confirm the newer one wins
        p1 = tmp_path / "wf_ml_20260101.csv"
        p2 = tmp_path / "wf_ml_20260201.csv"
        p1.write_text("pred_date,ls_ret\n2025-01-01,0.01\n")
        p2.write_text("pred_date,ls_ret\n2025-02-01,0.02\n")
        import os, time
        # Explicitly bump mtime so ordering is deterministic
        os.utime(p1, (time.time() - 100, time.time() - 100))
        os.utime(p2, (time.time(), time.time()))
        result = mli.find_latest_walkforward_csv(tmp_path)
        assert result == p2

    def test_loads_csv_with_datetime_parse(self, mock_wf_csv):
        df = mli.load_walkforward_df(mock_wf_csv)
        assert df is not None
        assert "pred_date" in df.columns
        assert pd.api.types.is_datetime64_any_dtype(df["pred_date"])
        assert len(df) == 8


# ── Chart tests ───────────────────────────────────────────────────────────────

@pytest.mark.skipif(not mli._DASH_AVAILABLE, reason="Dash/plotly not installed")
class TestChartBuilders:
    def test_shap_chart_empty_horizon(self, mock_model_file):
        insights = mli.load_model_insights(mock_model_file)
        # Replace SHAP dict with empty
        h = insights.horizons[20]
        empty_h = mli.HorizonInsights(
            horizon=h.horizon, feature_names=h.feature_names,
            feature_importance=h.feature_importance, shap_importance={},
            cv_ic=h.cv_ic, cv_ic_std=h.cv_ic_std, cv_ic_sharpe=h.cv_ic_sharpe,
            ic_train=h.ic_train, ic_val=h.ic_val, trained_date=h.trained_date,
        )
        fig = mli.create_shap_chart(empty_h)
        assert fig is not None
        assert "No SHAP data" in fig.layout.title.text

    def test_shap_chart_populated(self, mock_model_file):
        insights = mli.load_model_insights(mock_model_file)
        fig = mli.create_shap_chart(insights.horizons[20], top_n=3)
        assert len(fig.data) == 1
        assert len(fig.data[0].x) == 3
        assert "20d" in fig.layout.title.text

    def test_feature_importance_chart(self, mock_model_file):
        insights = mli.load_model_insights(mock_model_file)
        fig = mli.create_feature_importance_chart(insights.horizons[5])
        assert len(fig.data) == 1
        assert "5d" in fig.layout.title.text

    def test_cv_ic_chart_has_three_series(self, mock_model_file):
        insights = mli.load_model_insights(mock_model_file)
        fig = mli.create_cv_ic_chart(insights)
        # CV IC, Val IC, CV IC-Sharpe
        assert len(fig.data) == 3
        assert fig.data[0].name == "CV IC"

    def test_regime_weights_chart_stacks_horizons(self, mock_model_file):
        insights = mli.load_model_insights(mock_model_file)
        fig = mli.create_regime_weights_chart(insights)
        # One trace per horizon (3: 5/20/60)
        assert len(fig.data) == 3
        # Bar mode should be stack
        assert fig.layout.barmode == "stack"

    def test_equity_curve_with_empty_df(self):
        fig = mli.create_equity_curve_from_wf(pd.DataFrame())
        assert fig is not None
        assert "No walk-forward" in fig.layout.title.text

    def test_equity_curve_with_data(self, mock_wf_csv):
        df = mli.load_walkforward_df(mock_wf_csv)
        fig = mli.create_equity_curve_from_wf(df)
        # Long, Short, L/S spread
        assert len(fig.data) == 3
        names = [t.name for t in fig.data]
        assert "Long" in names and "Long/Short Spread" in names

    def test_quintile_chart_with_data(self, mock_wf_csv):
        df = mli.load_walkforward_df(mock_wf_csv)
        fig = mli.create_quintile_chart(df)
        assert len(fig.data) == 1
        assert len(fig.data[0].x) == 5  # Q1..Q5
        # Title reports L/S spread and monotonicity
        assert "Monotonic" in fig.layout.title.text

    def test_quintile_chart_missing_cols(self):
        df = pd.DataFrame({"pred_date": pd.date_range("2025-01-01", periods=3), "ls_ret": [0, 0, 0]})
        fig = mli.create_quintile_chart(df)
        assert "No quintile data" in fig.layout.title.text

    def test_regime_breakdown_chart_empty(self):
        fig = mli.create_regime_breakdown_chart(pd.DataFrame())
        assert "No regime breakdown" in fig.layout.title.text

    def test_regime_breakdown_chart_with_data(self, mock_wf_csv):
        df = mli.load_walkforward_df(mock_wf_csv)
        fig = mli.create_regime_breakdown_chart(df)
        assert len(fig.data) == 1
        # 4 distinct regimes in fixture
        assert len(fig.data[0].x) == 4


# ── Rank table tests ──────────────────────────────────────────────────────────

class TestRankRowsForTable:
    def test_empty_input(self):
        assert mli.rank_rows_for_table({}) == []

    def test_top_bottom_split(self):
        ranks = {f"SYM{i}": float(i) for i in range(30)}  # 0-29
        rows = mli.rank_rows_for_table(ranks, top_n=5)
        assert len(rows) == 10  # 5 top + 5 bottom
        # Top should be highest scores (SYM29..SYM25)
        top = [r for r in rows if r["bucket"] == "TOP"]
        assert top[0]["symbol"] == "SYM29"
        assert top[0]["score"] == 29.0
        assert top[0]["rank"] == 1
        # Bottom should be lowest scores (SYM4..SYM0)
        bottom = [r for r in rows if r["bucket"] == "BOTTOM"]
        assert bottom[-1]["symbol"] == "SYM0"
        assert bottom[-1]["rank"] == 30

    def test_rank_is_absolute_not_relative(self):
        # Rank should reflect position in full universe, not within bucket
        ranks = {f"S{i}": float(i) for i in range(20)}
        rows = mli.rank_rows_for_table(ranks, top_n=3)
        top = [r for r in rows if r["bucket"] == "TOP"]
        assert [r["rank"] for r in top] == [1, 2, 3]
        bottom = [r for r in rows if r["bucket"] == "BOTTOM"]
        # Bottom rank in universe of 20, top_n=3 → ranks 18, 19, 20
        assert [r["rank"] for r in bottom] == [18, 19, 20]

    def test_small_universe_all_returned(self):
        ranks = {"A": 10.0, "B": 20.0, "C": 30.0}
        rows = mli.rank_rows_for_table(ranks, top_n=10)
        # With top_n > universe, top and bottom overlap — expected behavior
        assert len(rows) > 0
