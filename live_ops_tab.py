"""Live Operations tab for the Dash workspace.

Turns the deployable breadth-collapse monitor into a decision-support
panel. Reads three inputs and renders four stacked panels:

Inputs
    - ``data/current_positions.json``       — portfolio state
    - ``data/exit_signal_log.jsonl``        — cron-appended verdict history
    - yfinance live quotes (prices + ^VIX) — best-effort, cached per session

Panels
    A. **Verdict card**       — today's GO/FLATTEN + position count + share
    B. **Positions table**    — symbol, entry, current, DD vs peak, flag
    C. **VIX & regime card**  — current VIX, tilt scalar, equity_frac, regime
    D. **Verdict history**    — last 30 days of cron-logged verdicts

The tab is intentionally lightweight: no cross-filter callbacks, no
downloadable exports. It exists to turn the cron monitor into a
glance-able operations dashboard — not another analytical playground.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.daily_exit_signal import (  # noqa: E402
    _fetch_closes,
    _load_positions,
    evaluate_breadth,
)

logger = logging.getLogger(__name__)

# Theme tokens — kept in sync with dashboard.py
BG = "#0d1117"
CARD = "#161b22"
TEXT = "#c9d1d9"
GREEN = "#3fb950"
RED = "#f85149"
GOLD = "#d29922"
BLUE = "#58a6ff"
PURPLE = "#bc8cff"
GRID = "#21262d"
BORDER = "#30363d"

try:
    import plotly.graph_objects as go
    import dash
    from dash import dcc, html, dash_table
    import dash_bootstrap_components as dbc
    _DASH_AVAILABLE = True
except ImportError:
    _DASH_AVAILABLE = False


POSITIONS_PATH = PROJECT_ROOT / "data" / "current_positions.json"
POSITIONS_PATH_FALLBACK = PROJECT_ROOT / "data" / "example_positions.json"
LOG_PATH = PROJECT_ROOT / "data" / "exit_signal_log.jsonl"


# ── Data loaders ─────────────────────────────────────────────────────────────


def _resolve_positions_path() -> Path:
    """Prefer live positions file; fall back to the example fixture."""
    return POSITIONS_PATH if POSITIONS_PATH.exists() else POSITIONS_PATH_FALLBACK


def _load_log_records(limit: int = 60) -> list[dict]:
    """Read the most recent JSONL verdict log records (oldest→newest).

    Returns an empty list if the log is missing — the panel degrades
    gracefully.
    """
    if not LOG_PATH.exists():
        return []
    try:
        lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        logger.warning("Failed to read log %s: %s", LOG_PATH, e)
        return []
    records: list[dict] = []
    for line in lines[-limit:]:
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _fetch_current_vix() -> Optional[float]:
    """Best-effort live VIX read. None if offline."""
    try:
        import yfinance as yf
        df = yf.download("^VIX", period="5d", auto_adjust=True, progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        return float(df["Close"].dropna().iloc[-1])
    except Exception as e:
        logger.warning("VIX fetch failed: %s", e)
        return None


def _vix_regime(vix: float, vix_neutral: float = 15.0, vix_max: float = 30.0) -> dict:
    """Replicate the overlay simulator's continuous VIX scaler for display.

    Same scheme as src/data/backtest.py simulate_portfolio_with_spy_overlay:
      - tilt = clip((vix_max - vix) / (vix_max - vix_neutral), 0, 1)
      - equity_frac = same ramp but floored at crisis_equity_min (default 0.3)

    Returns a dict with the three components + a regime label.
    """
    if vix_max <= vix_neutral:
        return {"tilt": 1.0, "equity_frac": 1.0, "regime": "—"}
    span = vix_max - vix_neutral
    tilt = float(np.clip((vix_max - vix) / span, 0.0, 1.0))
    equity_frac = max(tilt, 0.3)
    if vix < vix_neutral:
        regime = "NORMAL"
    elif vix < vix_max:
        regime = "ELEVATED"
    else:
        regime = "CRISIS"
    return {"tilt": round(tilt, 3), "equity_frac": round(equity_frac, 3), "regime": regime}


# ── Panel builders ───────────────────────────────────────────────────────────


def _kpi(label: str, value: str, color: str = TEXT) -> "html.Div":
    return html.Div([
        html.Div(label, style={"color": TEXT, "fontSize": "11px",
                               "textTransform": "uppercase",
                               "letterSpacing": "0.08em", "opacity": 0.7}),
        html.Div(value, style={"color": color, "fontSize": "28px",
                               "fontWeight": 700, "marginTop": "4px"}),
    ], style={"padding": "16px", "backgroundColor": CARD,
              "border": f"1px solid {BORDER}", "borderRadius": "8px"})


def _verdict_card(verdict_str: str, n_positions: int, n_drawdown: int,
                  share: float, dd_threshold: float, fraction_threshold: float) -> "html.Div":
    is_flat = verdict_str == "FLATTEN"
    color = RED if is_flat else GREEN
    chip = "🔴 FLATTEN" if is_flat else "🟢 GO"
    sub = ("全部平仓 — 触发广度崩溃规则"
           if is_flat else f"继续持有（{fraction_threshold:.0%} 阈值未达）")
    return dbc.Row([
        dbc.Col(_kpi("当前判决", chip, color), width=3),
        dbc.Col(_kpi("持仓数", str(n_positions)), width=3),
        dbc.Col(_kpi(f"DD 触发 (≥ {dd_threshold:.0%})",
                     f"{n_drawdown} / {n_positions}"), width=3),
        dbc.Col(_kpi("触发占比",
                     f"{share:.1%}",
                     color=(RED if share >= fraction_threshold else GREEN)),
                width=3),
    ], className="mb-2 g-3") , sub


def _positions_table(details: list[tuple[str, float]], dd_threshold: float) -> "html.Div":
    if not details:
        return html.Div("（无持仓）", style={"color": TEXT, "opacity": 0.6,
                                          "padding": "24px"})
    rows = []
    for sym, dd in sorted(details, key=lambda x: x[1]):
        flagged = dd <= -dd_threshold
        color = RED if flagged else (GOLD if dd < 0 else GREEN)
        rows.append({
            "symbol": sym,
            "dd_pct": round(dd * 100, 2),
            "flag": "⚠️" if flagged else "",
            "color": color,
        })
    df = pd.DataFrame(rows)
    table = dash_table.DataTable(
        columns=[
            {"name": "标记", "id": "flag"},
            {"name": "代码", "id": "symbol"},
            {"name": "自入场峰值的回撤 %", "id": "dd_pct",
             "type": "numeric", "format": {"specifier": "+.2f"}},
        ],
        data=df[["flag", "symbol", "dd_pct"]].to_dict("records"),
        style_table={"backgroundColor": CARD, "border": f"1px solid {BORDER}"},
        style_cell={"backgroundColor": CARD, "color": TEXT,
                    "border": f"1px solid {BORDER}",
                    "fontFamily": "monospace", "textAlign": "left"},
        style_header={"backgroundColor": BG, "color": BLUE,
                      "fontWeight": 700, "border": f"1px solid {BORDER}"},
        style_data_conditional=[
            {"if": {"filter_query": "{dd_pct} < -10", "column_id": "dd_pct"},
             "color": RED},
            {"if": {"filter_query": "{dd_pct} >= 0", "column_id": "dd_pct"},
             "color": GREEN},
        ],
        page_size=20,
    )
    return html.Div(table, style={"padding": "12px", "backgroundColor": CARD,
                                   "border": f"1px solid {BORDER}",
                                   "borderRadius": "8px"})


def _vix_panel(vix: Optional[float]) -> "html.Div":
    if vix is None:
        return dbc.Row([
            dbc.Col(_kpi("VIX", "—"), width=4),
            dbc.Col(_kpi("机制", "OFFLINE", color=GOLD), width=4),
            dbc.Col(_kpi("β 分档", "—"), width=4),
        ], className="mb-2 g-3")
    regime = _vix_regime(vix)
    regime_color = {
        "NORMAL": GREEN, "ELEVATED": GOLD, "CRISIS": RED,
    }.get(regime["regime"], TEXT)
    return dbc.Row([
        dbc.Col(_kpi("VIX (live)", f"{vix:.2f}"), width=3),
        dbc.Col(_kpi("机制", regime["regime"], color=regime_color), width=3),
        dbc.Col(_kpi("α 仓位倍率 (tilt)",
                     f"{regime['tilt']:.2f}×"), width=3),
        dbc.Col(_kpi("SPY β 覆盖",
                     f"{regime['equity_frac']:.2f}×"), width=3),
    ], className="mb-2 g-3")


def _history_figure(records: list[dict]) -> "go.Figure":
    """Verdict history over time — dots along a horizontal axis, coloured by
    verdict. Y is just 0 (single lane); hover carries the details.
    """
    fig = go.Figure()
    if not records:
        fig.update_layout(
            paper_bgcolor=BG, plot_bgcolor=BG,
            annotations=[dict(text="（日志为空 — cron 尚未运行过）",
                              xref="paper", yref="paper", x=0.5, y=0.5,
                              showarrow=False,
                              font=dict(color=TEXT, size=14))],
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            height=180, margin=dict(l=20, r=20, t=10, b=10),
        )
        return fig

    dates = [pd.Timestamp(r.get("as_of", r.get("ts_utc", ""))) for r in records]
    verdicts = [r.get("verdict", "?") for r in records]
    shares = [r.get("drawdown_share", 0.0) * 100 for r in records]
    n_pos = [r.get("n_positions", 0) for r in records]

    colors = [RED if v == "FLATTEN" else GREEN for v in verdicts]
    hovertext = [
        f"{d.strftime('%Y-%m-%d')}<br>"
        f"Verdict: <b>{v}</b><br>"
        f"Positions: {n}<br>"
        f"DD share: {s:.1f}%"
        for d, v, n, s in zip(dates, verdicts, n_pos, shares)
    ]
    fig.add_trace(go.Scatter(
        x=dates, y=shares,
        mode="markers+lines",
        marker=dict(size=10, color=colors,
                    line=dict(color=BORDER, width=1)),
        line=dict(color=GRID, width=1),
        hovertext=hovertext, hoverinfo="text",
        name="DD share",
    ))
    fig.add_hline(y=60, line_color=RED, line_dash="dot",
                  annotation=dict(text="FLATTEN threshold (60%)",
                                  font=dict(color=RED)))
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color=TEXT),
        xaxis=dict(gridcolor=GRID, title="评估日期"),
        yaxis=dict(gridcolor=GRID, title="DD 触发占比 (%)",
                   range=[-5, 105]),
        height=280, margin=dict(l=50, r=20, t=10, b=40),
    )
    return fig


# ── Public entrypoints ───────────────────────────────────────────────────────


def _evaluate_live() -> tuple[str, int, int, float, list[tuple[str, float]], dict]:
    """Compute today's live verdict. Returns:
      (verdict, n_positions, n_drawdown, share, details, config)
    If positions cannot be loaded or fetch fails, returns a neutral zero-state.
    """
    path = _resolve_positions_path()
    try:
        positions = _load_positions(path)
    except (FileNotFoundError, ValueError) as e:
        logger.warning("Positions load failed: %s", e)
        return "GO", 0, 0, 0.0, [], {"positions_file": str(path), "error": str(e)}

    if not positions:
        return "GO", 0, 0, 0.0, [], {"positions_file": str(path)}

    end = pd.Timestamp.today().normalize()
    earliest = min(p.entry_date for p in positions)
    try:
        closes = _fetch_closes(
            sorted({p.symbol for p in positions}),
            start=earliest - pd.Timedelta(days=7), end=end,
        )
    except Exception as e:
        logger.warning("Close fetch failed: %s", e)
        return "GO", len(positions), 0, 0.0, [], {
            "positions_file": str(path), "error": f"fetch failed: {e}",
        }

    dd_threshold = 0.10
    fraction_threshold = 0.60
    verdict = evaluate_breadth(
        positions, closes,
        dd_threshold=dd_threshold,
        fraction_threshold=fraction_threshold,
    )
    return (
        verdict.verdict,
        verdict.n_positions,
        verdict.n_drawdown,
        verdict.drawdown_share,
        verdict.details,
        {"positions_file": str(path),
         "dd_threshold": dd_threshold,
         "fraction_threshold": fraction_threshold},
    )


def build_live_ops_tab() -> "html.Div":
    """Construct the live-ops tab (eager render — no buttons)."""
    if not _DASH_AVAILABLE:
        return html.Div("Dash not available")

    verdict_str, n_pos, n_dd, share, details, cfg = _evaluate_live()
    vix = _fetch_current_vix()
    records = _load_log_records(limit=60)

    verdict_row, sub_caption = _verdict_card(
        verdict_str, n_pos, n_dd, share,
        dd_threshold=cfg.get("dd_threshold", 0.10),
        fraction_threshold=cfg.get("fraction_threshold", 0.60),
    )

    header = html.Div([
        html.H4("实时退出信号监控", style={"color": TEXT, "margin": 0}),
        html.Div(
            f"持仓文件: {cfg.get('positions_file', '—')}  |  "
            f"评估时刻: {datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC  |  "
            f"{sub_caption}",
            style={"color": TEXT, "opacity": 0.6, "fontSize": "12px",
                   "marginTop": "4px"}),
    ], style={"marginBottom": "16px"})

    if "error" in cfg:
        err = dbc.Alert(
            f"⚠️ {cfg['error']}",
            color="warning",
            style={"backgroundColor": CARD, "color": GOLD,
                   "border": f"1px solid {GOLD}"},
        )
    else:
        err = None

    return html.Div([
        header,
        err if err is not None else html.Div(),
        verdict_row,
        html.H6("持仓明细", style={"color": TEXT, "marginTop": "24px",
                                 "marginBottom": "8px"}),
        _positions_table(details, dd_threshold=cfg.get("dd_threshold", 0.10)),
        html.H6("VIX 机制状态", style={"color": TEXT, "marginTop": "24px",
                                     "marginBottom": "8px"}),
        _vix_panel(vix),
        html.H6("近期判决历史", style={"color": TEXT, "marginTop": "24px",
                                     "marginBottom": "8px"}),
        dcc.Graph(figure=_history_figure(records),
                  config={"displayModeBar": False}),
        html.Div(
            "提示：此面板由 scripts/cron_daily_exit_signal.py 每日追加的 "
            "data/exit_signal_log.jsonl 驱动。如判决历史为空，请配置 cron.",
            style={"color": TEXT, "opacity": 0.5, "fontSize": "11px",
                   "marginTop": "12px", "fontStyle": "italic"}),
    ])


def register_live_ops_callbacks(app: "dash.Dash") -> None:
    """No callbacks — the tab is eagerly rendered at build time.

    Kept as a no-op to match the conventions of portfolio_tab /
    ml_insights_tab so dashboard.py can wire it uniformly.
    """
    return
