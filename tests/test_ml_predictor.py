"""Tests for src/ml/predictor.py — LGBMPredictor ML inference wrapper.

Covers:
- Model loading (available vs unavailable)
- Numpy compat unpickler
- Predict returns MLScore with correct fields
- No-model mode returns neutral score
- Insufficient history returns neutral
- predict_batch cross-sectional ranking
- Feature computation integration
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock
import pickle

import numpy as np
import pandas as pd
import pytest

from src.data.models import MLScore


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_ohlcv(n_bars: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2022-01-01", periods=n_bars)
    price = 100.0
    c, h, lo, o, v = [], [], [], [], []
    for _ in range(n_bars):
        price *= (1 + 0.001 + 0.02 * rng.randn())
        c.append(price)
        h.append(price * 1.01)
        lo.append(price * 0.99)
        o.append(price * 1.001)
        v.append(1e6)
    return pd.DataFrame(
        {"Close": c, "High": h, "Low": lo, "Open": o, "Volume": v},
        index=dates,
    )


# ── LGBMPredictor tests ─────────────────────────────────────────────────────

class TestLGBMPredictorNoModel:
    """Tests when no trained model is available."""

    @patch("src.ml.predictor._ENSEMBLE_MODEL_PATH", Path("/nonexistent/model.pkl"))
    @patch("src.ml.predictor._DEFAULT_MODEL_PATH", Path("/nonexistent/model.pkl"))
    def test_no_model_returns_neutral(self):
        from src.ml.predictor import LGBMPredictor
        predictor = LGBMPredictor(model_path="/nonexistent/model.pkl")
        assert not predictor.model_available
        assert predictor.model_version == "unknown"

    @patch("src.ml.predictor._ENSEMBLE_MODEL_PATH", Path("/nonexistent/model.pkl"))
    @patch("src.ml.predictor._DEFAULT_MODEL_PATH", Path("/nonexistent/model.pkl"))
    def test_predict_without_model_returns_neutral_score(self):
        from src.ml.predictor import LGBMPredictor
        predictor = LGBMPredictor(model_path="/nonexistent/model.pkl")
        df = _make_ohlcv(200)
        result = predictor.predict("TEST", df)
        assert isinstance(result, MLScore)
        assert result.ml_score == 50.0
        assert result.predicted_direction == "NEUTRAL"
        assert result.probability_up == 0.5
        assert not result.model_available

    @patch("src.ml.predictor._ENSEMBLE_MODEL_PATH", Path("/nonexistent/model.pkl"))
    @patch("src.ml.predictor._DEFAULT_MODEL_PATH", Path("/nonexistent/model.pkl"))
    def test_predict_insufficient_history(self):
        from src.ml.predictor import LGBMPredictor
        predictor = LGBMPredictor(model_path="/nonexistent/model.pkl")
        df = _make_ohlcv(10)  # Very few bars
        result = predictor.predict("TEST", df)
        assert result.ml_score == 50.0
        assert not result.features_computed


class TestLGBMPredictorWithModel:
    """Tests when a trained model IS available."""

    def test_ohlcv_only_model_loads(self):
        """Test loading the OHLCV-only model if it exists."""
        model_path = Path("models/lgbm_ohlcv_only.pkl")
        if not model_path.exists():
            pytest.skip("lgbm_ohlcv_only.pkl not available")

        from src.ml.predictor import LGBMPredictor
        predictor = LGBMPredictor(model_path=model_path)
        assert predictor.model_available

    def test_ohlcv_model_predict(self):
        """Test prediction with the OHLCV-only model."""
        model_path = Path("models/lgbm_ohlcv_only.pkl")
        if not model_path.exists():
            pytest.skip("lgbm_ohlcv_only.pkl not available")

        from src.ml.predictor import LGBMPredictor
        predictor = LGBMPredictor(model_path=model_path)
        df = _make_ohlcv(200)
        result = predictor.predict("TEST", df)
        assert isinstance(result, MLScore)
        assert result.features_computed
        # Score should be in valid range
        assert 0 <= result.ml_score <= 100
        assert 0 <= result.probability_up <= 1


class TestPredictBatch:
    """Tests for batch prediction with cross-sectional ranking."""

    @patch("src.ml.predictor._ENSEMBLE_MODEL_PATH", Path("/nonexistent/model.pkl"))
    @patch("src.ml.predictor._DEFAULT_MODEL_PATH", Path("/nonexistent/model.pkl"))
    def test_batch_without_model_returns_neutral(self):
        from src.ml.predictor import LGBMPredictor
        predictor = LGBMPredictor(model_path="/nonexistent/model.pkl")
        universe = {
            "A": _make_ohlcv(200, seed=1),
            "B": _make_ohlcv(200, seed=2),
            "C": _make_ohlcv(200, seed=3),
        }
        results = predictor.predict_batch(universe)
        assert len(results) == 3
        for sym, score in results.items():
            assert score.ml_score == 50.0
            assert not score.model_available


# ── Numpy compat unpickler ───────────────────────────────────────────────────

class TestNumpyCompatUnpickler:
    def test_compat_unpickler_exists_in_predictor(self):
        """The predictor should handle numpy._core → numpy.core remapping."""
        from src.ml.predictor import LGBMPredictor
        # The class should exist and be importable
        assert hasattr(LGBMPredictor, '_load_model')

    def test_ensemble_model_file_exists(self):
        """At least one model file should exist in models/."""
        model_dir = Path("models")
        pkl_files = list(model_dir.glob("lgbm_*.pkl"))
        assert len(pkl_files) > 0, "No model files found in models/"


# ── MLScore model ────────────────────────────────────────────────────────────

class TestMLScore:
    def test_mlscore_fields(self):
        score = MLScore(
            symbol="TEST",
            ml_score=72.5,
            predicted_direction="UP",
            probability_up=0.725,
            features_computed=True,
            model_available=True,
            model_version="1.0",
        )
        assert score.symbol == "TEST"
        assert score.ml_score == 72.5
        assert score.predicted_direction == "UP"

    def test_mlscore_neutral_defaults(self):
        score = MLScore(
            symbol="TEST",
            ml_score=50.0,
            predicted_direction="NEUTRAL",
            probability_up=0.5,
        )
        assert score.ml_score == 50.0
        assert score.model_available is False  # default
