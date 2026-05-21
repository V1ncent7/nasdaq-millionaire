#!/usr/bin/env bash
set -e

# nasdaq-millionaire — First-time setup
# Usage: bash setup.sh

echo "=== nasdaq-millionaire Setup ==="
echo ""

# Check Python 3.11+
if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required. Install Python 3.11+ and retry."
  exit 1
fi

PY_MINOR=$(python3 -c "import sys; print(sys.version_info.minor)")
PY_MAJOR=$(python3 -c "import sys; print(sys.version_info.major)")

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 11 ]; }; then
  echo "Error: Python 3.11+ required. Found: $(python3 --version)"
  exit 1
fi

echo "Python version: $(python3 --version)"

# Create virtualenv if missing
if [ ! -d ".venv" ]; then
  echo "Creating .venv virtual environment..."
  python3 -m venv .venv
fi

# Activate
# shellcheck disable=SC1091
source .venv/bin/activate

# Upgrade pip and install dependencies
echo "Installing dependencies from requirements.txt..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

# Copy .env.example to .env if .env is missing
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo ""
  echo "WARNING  Please edit .env with your API keys before running the pipeline."
  echo "         Required: at least one LLM key + FINNHUB_API_KEY + FRED_API_KEY"
fi

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Next steps:"
echo "  1. Edit .env with your API keys (see .env.example for the full list)"
echo "  2. Activate the venv:           source .venv/bin/activate"
echo "  3. Run the analysis pipeline:   python main.py"
echo "  4. Launch the dashboard:        python dashboard.py   # http://localhost:8050"
echo "  5. Run tests:                   pytest"
echo "  6. Using Claude Code?           CLAUDE.md has full project context."
