#!/bin/bash
# Scheduled ML training and walk-forward backtest
# Created by Claude — intended for one-time cron execution
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PROJECT_DIR}/.venv/bin/python3"
LOG_DIR="${PROJECT_DIR}/logs"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="${LOG_DIR}/scheduled_train_${TIMESTAMP}.log"

mkdir -p "$LOG_DIR"

echo "=== Scheduled ML Training & Backtest ===" | tee -a "$LOG_FILE"
echo "Started: $(date)" | tee -a "$LOG_FILE"

cd "$PROJECT_DIR"

# Step 1: Train v9 ensemble with SHAP pruning and Optuna (50 trials)
echo "[1/3] Training multi-horizon ensemble with SHAP pruning + Optuna..." | tee -a "$LOG_FILE"
$PYTHON scripts/train_ml_model.py \
    --multi-horizon \
    --years 3 \
    --optuna 50 \
    --shap-prune \
    --output-path models/lgbm_ensemble_v9.pkl \
    2>&1 | tee -a "$LOG_FILE"

# Step 2: Run walk-forward backtest on the new model
echo "[2/3] Running walk-forward backtest..." | tee -a "$LOG_FILE"
$PYTHON scripts/backtest_ml.py \
    --years 5 \
    --train-years 3 \
    --test-months 6 \
    --step-months 3 \
    --output "${LOG_DIR}/backtest_v9_${TIMESTAMP}.csv" \
    2>&1 | tee -a "$LOG_FILE"

# Step 3: Run expanding window backtest for comparison
echo "[3/3] Running expanding window backtest..." | tee -a "$LOG_FILE"
$PYTHON scripts/backtest_ml.py \
    --years 5 \
    --train-years 3 \
    --test-months 6 \
    --step-months 3 \
    --expanding \
    --output "${LOG_DIR}/backtest_v9_expanding_${TIMESTAMP}.csv" \
    2>&1 | tee -a "$LOG_FILE"

echo "Completed: $(date)" | tee -a "$LOG_FILE"
echo "Log: $LOG_FILE"
echo "Review results before promoting v9 to production:"
echo "  cp models/lgbm_ensemble_v9.pkl models/lgbm_ensemble.pkl"
