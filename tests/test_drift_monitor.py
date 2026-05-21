"""Tests for src/ml/drift_monitor.py — model staleness, prediction logging, IC reporting."""
from __future__ import annotations

import csv
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.ml.drift_monitor import DriftMonitor


@pytest.fixture
def tmp_monitor(tmp_path):
    """Create a DriftMonitor with a temporary log directory."""
    return DriftMonitor(log_dir=tmp_path, hold_days=20)


class TestPredictionLogging:
    def test_log_creates_csv(self, tmp_monitor):
        tmp_monitor.log_prediction("AAPL", 72.0, "bullish", 0.68)
        csv_path = tmp_monitor._predictions_csv
        assert csv_path.exists()
        with open(csv_path) as f:
            reader = csv.reader(f)
            rows = list(reader)
        assert rows[0] == ["date", "symbol", "ml_score", "predicted_direction", "probability_up"]
        assert rows[1][1] == "AAPL"
        assert float(rows[1][2]) == 72.0

    def test_multiple_logs_append(self, tmp_monitor):
        tmp_monitor.log_prediction("AAPL", 72.0, "bullish", 0.68)
        tmp_monitor.log_prediction("MSFT", 35.0, "bearish", 0.30)
        with open(tmp_monitor._predictions_csv) as f:
            rows = list(csv.reader(f))
        assert len(rows) == 3  # header + 2 data rows

    def test_log_with_none_probability(self, tmp_monitor):
        tmp_monitor.log_prediction("TSLA", 50.0, "neutral", None)
        with open(tmp_monitor._predictions_csv) as f:
            rows = list(csv.reader(f))
        assert rows[1][4] == ""  # None → empty string


class TestStalenessCheck:
    def test_missing_model(self, tmp_monitor):
        result = tmp_monitor.check_model_staleness(Path("/nonexistent/model.pkl"))
        assert result["stale"] is True
        assert result["model_age_days"] == -1

    def test_fresh_model(self, tmp_path, tmp_monitor):
        model_file = tmp_path / "model.pkl"
        model_file.write_bytes(b"fake model data")
        result = tmp_monitor.check_model_staleness(model_file)
        assert result["stale"] is False
        assert result["model_age_days"] == 0

    def test_old_model(self, tmp_path):
        monitor = DriftMonitor(staleness_days=5, log_dir=tmp_path)
        model_file = tmp_path / "model.pkl"
        model_file.write_bytes(b"fake")
        # Backdate the file modification time
        import os
        old_time = (date.today() - timedelta(days=10)).timetuple()
        import time
        ts = time.mktime(old_time)
        os.utime(model_file, (ts, ts))
        result = monitor.check_model_staleness(model_file)
        assert result["stale"] is True
        assert result["model_age_days"] >= 9


class TestBackfillRealizedReturns:
    def test_no_csv_returns_zero(self, tmp_monitor):
        assert tmp_monitor.backfill_realized_returns() == 0

    def test_all_recent_nothing_to_fill(self, tmp_monitor):
        """Predictions from today should not be backfilled (within hold period)."""
        import pandas as pd
        data = {
            "date": [date.today().isoformat()] * 3,
            "symbol": ["AAPL", "MSFT", "GOOG"],
            "ml_score": [60, 40, 70],
            "predicted_direction": ["bullish", "bearish", "bullish"],
            "probability_up": [0.6, 0.4, 0.7],
        }
        pd.DataFrame(data).to_csv(tmp_monitor._predictions_csv, index=False)
        result = tmp_monitor.backfill_realized_returns()
        assert result == 0

    def test_already_filled_skipped(self, tmp_monitor):
        """Rows with realized_return already filled should be skipped."""
        import pandas as pd
        old_date = (date.today() - timedelta(days=60)).isoformat()
        data = {
            "date": [old_date, old_date],
            "symbol": ["AAPL", "MSFT"],
            "ml_score": [60, 40],
            "predicted_direction": ["bullish", "bearish"],
            "probability_up": [0.6, 0.4],
            "realized_return": [0.05, -0.03],  # Already filled
        }
        pd.DataFrame(data).to_csv(tmp_monitor._predictions_csv, index=False)
        result = tmp_monitor.backfill_realized_returns()
        assert result == 0

    def test_missing_yfinance_returns_zero(self, tmp_monitor, monkeypatch):
        """If yfinance is not importable, should gracefully return 0."""
        import pandas as pd
        import builtins
        old_date = (date.today() - timedelta(days=60)).isoformat()
        data = {
            "date": [old_date],
            "symbol": ["AAPL"],
            "ml_score": [60],
            "predicted_direction": ["bullish"],
            "probability_up": [0.6],
        }
        pd.DataFrame(data).to_csv(tmp_monitor._predictions_csv, index=False)

        original_import = builtins.__import__
        def mock_import(name, *args, **kwargs):
            if name == "yfinance":
                raise ImportError("mocked")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        result = tmp_monitor.backfill_realized_returns()
        assert result == 0


class TestHealthReport:
    def test_no_log_file(self, tmp_monitor):
        report = tmp_monitor.compute_health_report()
        assert report["n_observations"] == 0
        assert len(report["alerts"]) > 0

    def test_insufficient_observations(self, tmp_monitor):
        # Write 5 predictions with realized returns (less than 10 minimum)
        import pandas as pd
        data = {
            "date": [date.today().isoformat()] * 5,
            "symbol": ["AAPL", "MSFT", "GOOG", "NVDA", "TSLA"],
            "ml_score": [70, 30, 60, 80, 40],
            "predicted_direction": ["bullish", "bearish", "bullish", "bullish", "bearish"],
            "probability_up": [0.7, 0.3, 0.6, 0.8, 0.4],
            "realized_return": [0.05, -0.03, 0.02, 0.08, -0.01],
        }
        pd.DataFrame(data).to_csv(tmp_monitor._predictions_csv, index=False)
        report = tmp_monitor.compute_health_report()
        assert report["n_observations"] == 5
        assert any("need 10+" in a for a in report["alerts"])

    def test_healthy_model(self, tmp_monitor):
        """Feed perfect predictions → IC should be high, no alerts."""
        import pandas as pd
        n = 30
        scores = list(np.linspace(30, 80, n))
        returns = [s / 1000 for s in scores]  # Perfect rank correlation
        data = {
            "date": [date.today().isoformat()] * n,
            "symbol": [f"SYM{i}" for i in range(n)],
            "ml_score": scores,
            "predicted_direction": ["bullish" if s > 50 else "bearish" for s in scores],
            "probability_up": [s / 100 for s in scores],
            "realized_return": returns,
        }
        pd.DataFrame(data).to_csv(tmp_monitor._predictions_csv, index=False)
        report = tmp_monitor.compute_health_report()
        assert report["rolling_ic"] is not None
        assert report["rolling_ic"] > 0.5  # Strong correlation
        assert report["hit_rate"] is not None
        assert report["hit_rate"] >= 0.6
        assert len(report["alerts"]) == 0

    def test_degraded_model_alerts(self, tmp_monitor):
        """Feed anti-correlated predictions → alerts should fire."""
        import pandas as pd
        n = 20
        scores = list(np.linspace(30, 80, n))
        returns = [-s / 1000 for s in scores]  # Anti-correlated
        data = {
            "date": [date.today().isoformat()] * n,
            "symbol": [f"SYM{i}" for i in range(n)],
            "ml_score": scores,
            "predicted_direction": ["bullish" if s > 50 else "bearish" for s in scores],
            "probability_up": [s / 100 for s in scores],
            "realized_return": returns,
        }
        pd.DataFrame(data).to_csv(tmp_monitor._predictions_csv, index=False)
        report = tmp_monitor.compute_health_report()
        assert report["rolling_ic"] < 0
        assert len(report["alerts"]) > 0
