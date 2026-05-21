# nasdaq-millionaire

AI-driven Nasdaq stock analysis system — multi-LLM analyst agents, Tier-1 ML alpha factors, and daily ranked signals delivered via Feishu/Lark bot.

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

---

> **Disclaimer**
>
> **This is a personal research and educational project. Nothing in this repository constitutes financial advice or an offer to buy or sell any security. Past backtest performance does not guarantee future results. All trading involves significant risk of loss. Use at your own risk.**

---

## Features

- **Multi-LLM analyst agents** — Anthropic Claude, DeepSeek V4 Pro, and Volcengine Doubao act as specialised analysts (fundamentals, technicals, sentiment, risk, chief strategist) running in parallel
- **Tier-1 cross-sectional ML alpha** — LightGBM models trained on Alpha158-style factors; SHAP-explained predictions fused with LLM scores
- **Daily signal generation** — ranked watchlist with BUY / HOLD / SELL verdicts, sizing guidance, and stop-loss targets written to a structured signal log
- **Feishu / Lark bot integration** — one-way webhook push and interactive two-way WebSocket bot for on-demand queries
- **Backtest harness** — walk-forward validation, SPY-overlay strategy, survivorship-bias correction
- **Dash / Plotly dashboard** — operator view (`operator_view.py`) and retail-facing dashboard (`dashboard.py`) with ML insights tab and live-ops tab
- **Alpaca paper-trading bridge** — order execution, position tracking, exit manager, cost model, and FastAPI trading server (`server.py`)
- **Named philosopher agents** — Buffett, Damodaran, Cathie Wood, Burry, Peter Lynch perspective overlays
- **Bull / Bear debate** — optional structured adversarial debate with a judge agent

## Architecture

```
Market Data                 Analyst Agents (LLMs)           Outputs
──────────────              ──────────────────────          ──────────────────
Finnhub (news)  ──┐         fundamental_analyst             Signal Log (JSONL)
FRED (macro)    ──┼──────►  technical_analyst   ──────────► Feishu / Lark push
yfinance        ──┘         sentiment_analyst               Dashboard (Dash)
Alpaca (OHLCV)  ──┐         risk_manager                    Alpaca paper trades
Alpha158 quant  ──┘         chief_strategist    ──────────► data/daily_signal_log.jsonl

                            ML Predictor (LightGBM)
                            Cross-Sectional Score Fusion
```

## Quick Start

```bash
git clone https://github.com/V1ncent7/nasdaq-millionaire.git
cd nasdaq-millionaire
bash setup.sh
# Edit .env with your API keys (see Configuration below)
python main.py
```

## Prerequisites

- Python 3.11 or higher
- At least one LLM provider API key (Anthropic, DeepSeek, or Volcengine)
- Finnhub and FRED API keys for market data (both have free tiers)

## Configuration

```bash
cp .env.example .env   # or let setup.sh do this for you
```

Key settings in `.env`:

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | One of the three | Anthropic Claude API key |
| `DEEPSEEK_API_KEY` | One of the three | DeepSeek platform key |
| `ARK_API_KEY` / `ARK_ENDPOINT_ID` | One of the three | Volcengine Doubao |
| `FINNHUB_API_KEY` | Yes | Stock news and events |
| `FRED_API_KEY` | Yes | Macro data (free at fred.stlouisfed.org) |
| `FEISHU_WEBHOOK_URL` | For push notifications | Feishu custom bot webhook |
| `ALPACA_API_KEY` / `ALPACA_API_SECRET` | For paper trading | Alpaca paper trading keys |

See `.env.example` for the full list of 18 variables with inline documentation.

Tunables (watchlist, LLM model selection, debate settings, logging) live in `config/settings.yaml`.

## Entry Points

| File | Purpose |
|---|---|
| `main.py` | Full analysis pipeline — runs all agents for watchlist and writes signal log |
| `dashboard.py` | Retail-facing Dash dashboard on `http://localhost:8050` |
| `operator_view.py` | Operator / power-user dashboard |
| `server.py` | FastAPI trading API server (broker bridge) |
| `scripts/daily_portfolio_signal.py` | Daily cron: portfolio signal with Feishu push |
| `scripts/daily_exit_signal.py` | Daily cron: exit / stop-loss scan |
| `scripts/train_ml_model.py` | Train or retrain the LightGBM alpha model |
| `scripts/backtest_ml.py` | Run walk-forward backtest |
| `scripts/market_scanner.py` | Universe scan for new candidates |

## Project Layout

```
nasdaq-millionaire/
├── main.py                  # Primary analysis entry point
├── dashboard.py             # Dash retail dashboard
├── operator_view.py         # Dash operator dashboard
├── server.py                # FastAPI trading server
├── config/
│   └── settings.yaml        # Watchlist, LLM model, feature flags
├── roles/                   # LLM analyst role definitions (19 roles)
├── src/
│   ├── agents/              # Agent classes (fundamental, technical, risk, strategist…)
│   ├── llm/                 # LLM providers (claude.py, deepseek.py, volcengine_llm.py)
│   ├── data/                # Data fetchers and quant factor computation
│   ├── ml/                  # ML predictor, drift monitor, portfolio optimizer
│   ├── risk/                # Position sizer, stress test
│   ├── portfolio/           # Composition, rebalancer
│   ├── execution/           # Exit manager, cost model, signal router
│   ├── notify/              # Feishu webhook + WebSocket bot
│   ├── rag/                 # Macro RAG context
│   ├── memory/              # Episodic memory
│   └── pipeline.py          # Orchestrates all agents for one analysis pass
├── scripts/                 # Standalone operational scripts and cron jobs
├── tests/                   # pytest test suite (80+ tests)
├── models/                  # Trained model artifacts (gitignored)
├── data/                    # Runtime data: signal log, cache, positions (gitignored)
└── docs/                    # Whitepapers and design documents
```

## Development

```bash
# Install dependencies
bash setup.sh

# Run tests
pytest

# Lint (ruff)
ruff check .

# Run a single script
python scripts/market_scanner.py
```

## Using with Claude Code

This project includes a `CLAUDE.md` that gives Claude Code full project context — common commands, architecture, key files, and how to add a new LLM provider.

```bash
claude    # Start Claude Code — reads CLAUDE.md automatically
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch naming, commit conventions, and PR requirements.

## License

MIT — see [LICENSE](LICENSE)
