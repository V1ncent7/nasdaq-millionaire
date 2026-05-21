#!/usr/bin/env python3
"""Model health check and auto-retrain trigger.

Checks the ML model for staleness (file age) and predictive drift (IC and hit
rate against realized returns). Optionally triggers retraining if the model
is stale or degraded.

Usage:
    # Check model health only (print report)
    python scripts/check_model_health.py

    # Check and auto-retrain if stale or degraded
    python scripts/check_model_health.py --auto-retrain

    # Customize thresholds
    python scripts/check_model_health.py --staleness-days 14 --min-ic 0.05

    # Backfill realized returns (run daily after market close)
    python scripts/check_model_health.py --backfill
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.drift_monitor import DriftMonitor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Default model paths (matching predictor.py)
_DEFAULT_MODEL = PROJECT_ROOT / "models" / "lgbm_alpha158.pkl"
_ENSEMBLE_MODEL = PROJECT_ROOT / "models" / "lgbm_ensemble.pkl"


def _find_model_path() -> Path:
    """Find the active model file."""
    if _ENSEMBLE_MODEL.exists():
        return _ENSEMBLE_MODEL
    return _DEFAULT_MODEL


def _run_retrain() -> bool:
    """Execute the training script. Returns True on success."""
    train_script = PROJECT_ROOT / "scripts" / "train_ml_model.py"
    if not train_script.exists():
        logger.error("Training script not found: %s", train_script)
        return False

    logger.info("=" * 60)
    logger.info("STARTING MODEL RETRAINING")
    logger.info("=" * 60)

    result = subprocess.run(
        [sys.executable, str(train_script)],
        cwd=str(PROJECT_ROOT),
        capture_output=False,
    )
    if result.returncode == 0:
        logger.info("Retraining completed successfully.")
        return True
    else:
        logger.error("Retraining failed with exit code %d", result.returncode)
        return False


def main():
    parser = argparse.ArgumentParser(description="Check ML model health and optionally retrain")
    parser.add_argument(
        "--staleness-days", type=int, default=30,
        help="Days after which model is considered stale (default: 30)",
    )
    parser.add_argument(
        "--min-ic", type=float, default=0.03,
        help="Minimum rolling IC threshold (default: 0.03)",
    )
    parser.add_argument(
        "--min-hit-rate", type=float, default=0.50,
        help="Minimum hit rate threshold (default: 0.50)",
    )
    parser.add_argument(
        "--window-days", type=int, default=60,
        help="Rolling window for IC/hit rate computation (default: 60)",
    )
    parser.add_argument(
        "--backfill", action="store_true",
        help="Backfill realized returns for past predictions before checking health",
    )
    parser.add_argument(
        "--auto-retrain", action="store_true",
        help="Automatically trigger retraining if model is stale or degraded",
    )
    args = parser.parse_args()

    monitor = DriftMonitor(
        staleness_days=args.staleness_days,
        min_ic=args.min_ic,
        min_hit_rate=args.min_hit_rate,
    )

    model_path = _find_model_path()

    # 1. Staleness check
    logger.info("=" * 60)
    logger.info("MODEL HEALTH CHECK")
    logger.info("=" * 60)

    staleness = monitor.check_model_staleness(model_path)
    if model_path.exists():
        logger.info("Model file: %s", model_path)
        logger.info("Model age: %d days (threshold: %d)", staleness["model_age_days"], args.staleness_days)
    else:
        logger.warning("No model file found at %s", model_path)

    if staleness["stale"]:
        logger.warning("STATUS: STALE — %s", staleness["message"])
    else:
        logger.info("STATUS: Model age OK")

    # 2. Backfill realized returns
    if args.backfill:
        logger.info("-" * 40)
        logger.info("Backfilling realized returns...")
        n_filled = monitor.backfill_realized_returns()
        logger.info("Backfilled %d predictions", n_filled)

    # 3. Predictive drift check
    logger.info("-" * 40)
    report = monitor.compute_health_report(window_days=args.window_days)
    logger.info("Observations in window: %d", report["n_observations"])

    if report["rolling_ic"] is not None:
        logger.info("Rolling IC: %.4f (threshold: %.4f)", report["rolling_ic"], args.min_ic)
    else:
        logger.info("Rolling IC: N/A (insufficient data)")

    if report["hit_rate"] is not None:
        logger.info("Hit rate: %.1f%% (threshold: %.0f%%)",
                     report["hit_rate"] * 100, args.min_hit_rate * 100)
    else:
        logger.info("Hit rate: N/A (insufficient data)")

    # 4. Alerts summary
    needs_retrain = staleness["stale"]
    if report["alerts"]:
        logger.info("-" * 40)
        logger.info("ALERTS:")
        for alert in report["alerts"]:
            logger.warning("  %s", alert)
            if "degrading" in alert.lower() or "poor" in alert.lower():
                needs_retrain = True

    if not report["alerts"] and not staleness["stale"]:
        logger.info("-" * 40)
        logger.info("RESULT: Model is healthy. No action needed.")
    elif needs_retrain:
        logger.info("-" * 40)
        logger.warning("RESULT: Model needs retraining.")

    # 5. Auto-retrain
    if args.auto_retrain and needs_retrain:
        _run_retrain()
    elif args.auto_retrain and not needs_retrain:
        logger.info("Auto-retrain: model is healthy, skipping.")

    return 0 if not needs_retrain else 1


if __name__ == "__main__":
    sys.exit(main())
