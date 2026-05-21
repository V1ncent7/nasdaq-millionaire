"""Trading API server entry point.

Starts the FastAPI server alongside the existing CLI (main.py).
The existing analysis pipeline is unmodified — this is a new process.

Usage:
    python server.py
    # or
    uvicorn server:app --host 127.0.0.1 --port 8000 --reload

Safety: Paper trading mode is the default. To enable live trading:
  1. Set trading.mode = "live" in config/settings.yaml
  2. Set trading.live.acknowledged = true
  3. Set ALPACA_API_KEY and ALPACA_API_SECRET environment variables
  4. Set broker.provider = "alpaca" and broker.alpaca.paper = false

The server will print a large warning banner on startup indicating the mode.
"""
from __future__ import annotations

import os
import uvicorn

from src.api.app import create_app
from src.config import load_and_validate_config


def load_config() -> dict:
    config_path = os.environ.get("CONFIG_PATH", "config/settings.yaml")
    return load_and_validate_config(config_path)


config = load_config()
app = create_app(config)


if __name__ == "__main__":
    api_cfg = config.get("api", {})
    uvicorn.run(
        "server:app",
        host=api_cfg.get("host", "127.0.0.1"),
        port=api_cfg.get("port", 8000),
        reload=False,
        log_level="info",
    )
