"""Model Drift Monitor — tracks ML prediction accuracy over time.

Logs predictions at inference time and checks realized returns after the
hold period. Alerts when:
  1. Model file is older than `staleness_days` (default 30).
  2. Rolling IC (rank correlation of predictions vs. realized returns) drops
     below `min_ic` (default 0.03).
  3. Hit rate (% of correct directional calls) drops below `min_hit_rate`.

Prediction log is stored as a lightweight CSV under `data/ml_monitor/`.
No LLM calls. No external dependencies beyond pandas/numpy/scipy.
"""
from __future__ import annotations

import csv
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_LOG_DIR = Path(__file__).resolve().parents[2] / "data" / "ml_monitor"
_PREDICTIONS_CSV = _LOG_DIR / "predictions.csv"
_CSV_COLUMNS = ["date", "symbol", "ml_score", "predicted_direction", "probability_up"]


class DriftMonitor:
    """Lightweight ML model health monitor."""

    def __init__(
        self,
        staleness_days: int = 30,
        min_ic: float = 0.03,
        min_hit_rate: float = 0.50,
        hold_days: int = 20,
        log_dir: Optional[Path] = None,
    ) -> None:
        self.staleness_days = staleness_days
        self.min_ic = min_ic
        self.min_hit_rate = min_hit_rate
        self.hold_days = hold_days
        self._log_dir = log_dir or _LOG_DIR
        self._predictions_csv = self._log_dir / "predictions.csv"
        self._log_dir.mkdir(parents=True, exist_ok=True)

    # ── Logging ───────────────────────────────────────────────────────────────

    def log_prediction(
        self,
        symbol: str,
        ml_score: float,
        predicted_direction: str,
        probability_up: Optional[float],
    ) -> None:
        """Append a prediction record (called at inference time)."""
        file_exists = self._predictions_csv.exists()
        with open(self._predictions_csv, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(_CSV_COLUMNS)
            writer.writerow([
                date.today().isoformat(),
                symbol,
                round(ml_score, 2),
                predicted_direction,
                round(probability_up, 4) if probability_up is not None else "",
            ])

    # ── Staleness check ───────────────────────────────────────────────────────

    def check_model_staleness(self, model_path: Path) -> dict:
        """Check if the model file is older than staleness_days.

        Returns dict with 'stale' (bool), 'model_age_days' (int), and 'message'.
        """
        if not model_path.exists():
            return {
                "stale": True,
                "model_age_days": -1,
                "message": f"Model file not found: {model_path}",
            }
        mtime = datetime.fromtimestamp(model_path.stat().st_mtime)
        age_days = (datetime.now() - mtime).days
        is_stale = age_days > self.staleness_days
        msg = ""
        if is_stale:
            msg = (
                f"Model is {age_days} days old (threshold: {self.staleness_days}d). "
                "Consider retraining with scripts/train_ml_model.py."
            )
            logger.warning(f"[DriftMonitor] {msg}")
        return {
            "stale": is_stale,
            "model_age_days": age_days,
            "message": msg,
        }

    # ── Realized return backfill ──────────────────────────────────────────────

    def backfill_realized_returns(self) -> int:
        """Download prices and fill realized returns for predictions older than hold_days.

        Returns the number of rows backfilled.
        """
        if not self._predictions_csv.exists():
            return 0

        df = pd.read_csv(self._predictions_csv, dtype={"symbol": str})
        if "realized_return" not in df.columns:
            df["realized_return"] = np.nan

        cutoff = (date.today() - timedelta(days=self.hold_days + 5)).isoformat()
        need_fill = df[
            (df["realized_return"].isna()) & (df["date"] <= cutoff)
        ]
        if need_fill.empty:
            return 0

        filled = 0
        try:
            import yfinance as yf
        except ImportError:
            logger.debug("yfinance not available for backfill")
            return 0

        symbols = need_fill["symbol"].unique().tolist()
        # Batch download
        start_date = (
            pd.Timestamp(need_fill["date"].min()) - timedelta(days=5)
        ).strftime("%Y-%m-%d")
        end_date = (date.today() + timedelta(days=1)).isoformat()

        try:
            prices = yf.download(
                symbols if len(symbols) > 1 else symbols[0],
                start=start_date, end=end_date,
                progress=False, auto_adjust=True,
            )
            if prices is None or prices.empty:
                return 0
            close = prices["Close"]
            if isinstance(close, pd.Series):
                close = close.to_frame(name=symbols[0])
        except Exception as e:
            logger.debug(f"Backfill download failed: {e}")
            return 0

        for idx in need_fill.index:
            sym = df.at[idx, "symbol"]
            pred_date = pd.Timestamp(df.at[idx, "date"])
            target_date = pred_date + pd.offsets.BDay(self.hold_days)
            if sym not in close.columns:
                continue
            col = close[sym].dropna()
            if pred_date not in col.index:
                # Find nearest trading day
                mask = col.index >= pred_date
                if not mask.any():
                    continue
                pred_date = col.index[mask][0]
            mask_t = col.index >= target_date
            if not mask_t.any():
                continue
            exit_date = col.index[mask_t][0]
            entry_price = float(col.loc[pred_date])
            exit_price = float(col.loc[exit_date])
            if entry_price > 0:
                df.at[idx, "realized_return"] = round(
                    (exit_price - entry_price) / entry_price, 5,
                )
                filled += 1

        if filled > 0:
            df.to_csv(self._predictions_csv, index=False)
            logger.info(f"[DriftMonitor] Backfilled {filled} realized returns")
        return filled

    # ── IC & hit rate computation ─────────────────────────────────────────────

    def compute_health_report(self, window_days: int = 60) -> dict:
        """Compute rolling IC and hit rate over the last `window_days`.

        Returns dict with:
          - rolling_ic: Spearman rank correlation of ml_score vs realized_return
          - hit_rate: fraction of correct directional predictions
          - n_observations: number of scored predictions in window
          - alerts: list of warning strings (empty if healthy)
        """
        result = {
            "rolling_ic": None,
            "hit_rate": None,
            "n_observations": 0,
            "alerts": [],
        }

        if not self._predictions_csv.exists():
            result["alerts"].append("No prediction log found — monitor has no data yet.")
            return result

        df = pd.read_csv(self._predictions_csv, dtype={"symbol": str})
        if "realized_return" not in df.columns:
            result["alerts"].append("No realized returns backfilled yet.")
            return result

        cutoff = (date.today() - timedelta(days=window_days)).isoformat()
        recent = df[(df["date"] >= cutoff) & df["realized_return"].notna()].copy()

        n = len(recent)
        result["n_observations"] = n
        if n < 10:
            result["alerts"].append(
                f"Only {n} scored predictions in last {window_days}d (need 10+)."
            )
            return result

        # Rolling IC (Spearman)
        from scipy.stats import spearmanr
        ic, _ = spearmanr(recent["ml_score"], recent["realized_return"])
        if not np.isnan(ic):
            result["rolling_ic"] = round(float(ic), 4)
            if ic < self.min_ic:
                result["alerts"].append(
                    f"Rolling IC={ic:.4f} below minimum {self.min_ic}. "
                    "Model may be degrading — consider retraining."
                )
                logger.warning(f"[DriftMonitor] IC degradation: {ic:.4f}")

        # Hit rate: did the prediction direction match realized return sign?
        recent["predicted_up"] = recent["ml_score"] > 50
        recent["actual_up"] = recent["realized_return"] > 0
        hits = (recent["predicted_up"] == recent["actual_up"]).sum()
        hit_rate = hits / n
        result["hit_rate"] = round(hit_rate, 4)
        if hit_rate < self.min_hit_rate:
            result["alerts"].append(
                f"Hit rate={hit_rate:.1%} below minimum {self.min_hit_rate:.0%}. "
                "Model directional accuracy is poor."
            )
            logger.warning(f"[DriftMonitor] Hit rate degradation: {hit_rate:.1%}")

        if not result["alerts"]:
            logger.info(
                f"[DriftMonitor] Model healthy: IC={result['rolling_ic']}, "
                f"hit_rate={result['hit_rate']:.1%}, n={n}"
            )

        return result
