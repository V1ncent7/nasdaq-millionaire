"""Operator Dashboard — plain-language portfolio ops view, v2.

Answers three questions on one scrollable page:

    1. Is now a good time to add to the market?        → regime banner
    2. What should I do with each holding?             → 4-way action cards
    3. If I do add money, what to buy?                 → scanner candidates

Inputs:
    - data/current_positions.json   (portfolio: symbol + shares + avg_cost)
    - data/watchlist.json           (scan universe + exposure groups)
    - Live yfinance for prices + ^SPY + watchlist OHLCV

Run:
    python operator_view.py --port 8060
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.daily_portfolio_signal import (  # noqa: E402
    DEFAULT_ADD_SCORE_THRESHOLD,
    DEFAULT_STOP_THRESHOLD,
    DEFAULT_TAKE_PROFIT_THRESHOLD,
    PositionInfo,
    evaluate_portfolio,
)
from scripts.market_scanner import (  # noqa: E402
    load_watchlist,
    scan_watchlist,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("operator")

# Theme
BG = "#0b1220"
CARD = "#131d31"
CARD_HI = "#1a263e"
TEXT = "#e6edf3"
DIM = "#8b98a6"
GREEN = "#4ade80"
YELLOW = "#facc15"
RED = "#f87171"
BLUE = "#60a5fa"
PURPLE = "#c084fc"
ORANGE = "#fb923c"
BORDER = "#1f2937"

try:
    import plotly.graph_objects as go
    import dash
    from dash import dcc, html
    import dash_bootstrap_components as dbc
    _DASH_AVAILABLE = True
except ImportError:
    _DASH_AVAILABLE = False


POSITIONS_PATH = PROJECT_ROOT / "data" / "current_positions.json"
WATCHLIST_PATH = PROJECT_ROOT / "data" / "watchlist.json"
SIGNAL_LOG_PATH = PROJECT_ROOT / "data" / "daily_signal_log.jsonl"
FILL_HISTORY_PATH = PROJECT_ROOT / "data" / "fill_history.jsonl"

REGIME_STYLE = {
    "NORMAL":    {"color": GREEN,  "emoji": "🟢", "zh": "正常"},
    "CAUTION":   {"color": YELLOW, "emoji": "🟡", "zh": "警示"},
    "DEFENSIVE": {"color": ORANGE, "emoji": "🟠", "zh": "防御"},
    "CRISIS":    {"color": RED,    "emoji": "🔴", "zh": "危机"},
}
ACTION_STYLE = {
    "STOP_LOSS":   {"color": RED,    "emoji": "🔴", "zh": "止损", "rank": 0},
    "TAKE_PROFIT": {"color": ORANGE, "emoji": "🟠", "zh": "止盈", "rank": 1},
    "ADD":         {"color": BLUE,   "emoji": "🔵", "zh": "加仓", "rank": 2},
    "HOLD":        {"color": GREEN,  "emoji": "🟢", "zh": "保持", "rank": 3},
}


# ── Data layer ────────────────────────────────────────────────────────────────


def _load_positions() -> list[PositionInfo]:
    if not POSITIONS_PATH.exists():
        return []
    raw = json.loads(POSITIONS_PATH.read_text(encoding="utf-8"))
    positions: list[PositionInfo] = []
    for row in raw:
        avg_cost = row.get("avg_cost")
        try:
            avg_cost_f = float(avg_cost) if avg_cost is not None else None
            if avg_cost_f is not None and avg_cost_f <= 0:
                avg_cost_f = None
        except (TypeError, ValueError):
            avg_cost_f = None
        positions.append(PositionInfo(
            symbol=str(row["symbol"]).upper(),
            entry_date=pd.Timestamp(row["entry_date"]).tz_localize(None),
            avg_cost=avg_cost_f,
            shares=float(row.get("shares", 0) or 0),
            note=str(row.get("note", "")),
        ))
    return positions


def _fetch_history(symbols: list[str], days: int = 400) -> dict[str, pd.Series]:
    """Batch-download closes for a symbol list."""
    if not symbols:
        return {}
    try:
        import yfinance as yf
        end = datetime.today()
        start = end - timedelta(days=days)
        df = yf.download(
            symbols, start=start.strftime("%Y-%m-%d"),
            end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
            auto_adjust=True, progress=False, group_by="column",
        )
    except Exception as e:
        logger.warning("yfinance batch failed: %s", e)
        return {}

    if df is None or df.empty:
        return {}
    out: dict[str, pd.Series] = {}
    if isinstance(df.columns, pd.MultiIndex) and "Close" in df.columns.get_level_values(0):
        close = df["Close"]
        for sym in symbols:
            if sym in close.columns:
                s = close[sym].dropna().astype(float)
                if len(s):
                    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                    out[sym] = s
    else:
        if "Close" in df.columns and len(symbols) == 1:
            s = df["Close"].dropna().astype(float)
            if len(s):
                s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                out[symbols[0]] = s
    return out


# ── State computation ─────────────────────────────────────────────────────────


def _evaluate_all() -> dict:
    positions = _load_positions()
    if not positions:
        return {"empty": True}

    portfolio_symbols = sorted({p.symbol for p in positions})

    # Watchlist
    watchlist_syms: list[str] = []
    exposure_groups: dict[str, list[str]] = {}
    if WATCHLIST_PATH.exists():
        try:
            watchlist_syms, exposure_groups = load_watchlist(WATCHLIST_PATH)
        except Exception as e:
            logger.warning("Failed to load watchlist: %s", e)

    universe = sorted(set(portfolio_symbols + watchlist_syms + ["SPY"]))
    history = _fetch_history(universe, days=420)

    spy = history.get("SPY")
    if spy is None or spy.empty:
        return {"empty": False, "error": "SPY 数据不可用，无法计算大盘机制", "positions": []}

    signal = evaluate_portfolio(
        positions=positions,
        closes={s: history[s] for s in portfolio_symbols if s in history},
        spy_closes=spy,
    )

    held = set(portfolio_symbols)
    candidates = scan_watchlist(
        closes={s: history[s] for s in watchlist_syms if s in history},
        regime=signal.regime,
        held_symbols=held,
        watchlist_symbols=watchlist_syms,
        exposure_groups=exposure_groups,
        top_n=5,
    )

    return {
        "empty": False,
        "signal": signal,
        "candidates": candidates,
        "as_of": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "position_notes": {p.symbol: p.note for p in positions},
    }


# ── Liveness indicator ───────────────────────────────────────────────────────


def _liveness_badge() -> "html.Div":
    """Read the last record's ts_utc and render a colour-coded freshness chip.

    Thresholds:
      ≤ 36h   → GREEN  (cron ran today or yesterday)
      ≤ 72h   → YELLOW (missed one trading day, might be weekend)
      >  72h  → RED    (cron is broken)
      missing → DIM    (never run)
    """
    if not SIGNAL_LOG_PATH.exists() or SIGNAL_LOG_PATH.stat().st_size == 0:
        color, label = DIM, "Cron 未运行"
        sub = "尚无信号记录"
    else:
        try:
            last_line = SIGNAL_LOG_PATH.read_text(encoding="utf-8").splitlines()[-1]
            rec = json.loads(last_line)
            ts_str = rec.get("ts_utc", "")
            ts = pd.Timestamp(ts_str)
            if ts.tz is not None:
                ts = ts.tz_localize(None)
            age = (pd.Timestamp.utcnow().tz_localize(None) - ts).total_seconds() / 3600.0
            if age <= 36:
                color, label = GREEN, "Cron 正常"
            elif age <= 72:
                color, label = YELLOW, "Cron 延迟"
            else:
                color, label = RED, "Cron 异常"
            if age < 1:
                sub = f"{int(age * 60)} 分钟前"
            elif age < 48:
                sub = f"{age:.1f} 小时前"
            else:
                sub = f"{age / 24:.1f} 天前"
        except Exception:
            color, label, sub = YELLOW, "Cron 状态未知", "日志解析失败"

    return html.Div([
        html.Div([
            html.Span("●  ", style={"color": color, "fontSize": "18px"}),
            html.Span(label, style={"color": color, "fontWeight": 700,
                                     "fontSize": "13px"}),
        ]),
        html.Div(f"上次信号 {sub}",
                 style={"color": DIM, "fontSize": "11px",
                        "textAlign": "right"}),
    ], style={"padding": "8px 14px", "border": f"1px solid {color}",
              "borderRadius": "8px", "backgroundColor": CARD})


# ── UI primitives ─────────────────────────────────────────────────────────────


def _kpi(label: str, value: str, color: str = TEXT, sub: Optional[str] = None,
         width: int = 3) -> "dbc.Col":
    body = [
        html.Div(label, style={"color": DIM, "fontSize": "12px",
                                "textTransform": "uppercase",
                                "letterSpacing": "0.08em",
                                "marginBottom": "8px"}),
        html.Div(value, style={"color": color, "fontSize": "28px",
                                "fontWeight": 700}),
    ]
    if sub:
        body.append(html.Div(sub, style={"color": DIM, "fontSize": "13px",
                                          "marginTop": "4px"}))
    return dbc.Col(
        html.Div(body, style={"padding": "20px", "backgroundColor": CARD,
                              "border": f"1px solid {BORDER}",
                              "borderRadius": "12px", "height": "100%"}),
        width=width,
    )


# ── Section: regime banner ────────────────────────────────────────────────────


def _regime_banner(signal) -> "html.Div":
    regime = signal.regime
    style = REGIME_STYLE.get(regime.regime, REGIME_STYLE["NORMAL"])
    regime_color = style["color"]
    dd_pct = abs(regime.spy_dd) * 100

    return html.Div([
        html.Div([
            html.Div(style["emoji"], style={"fontSize": "68px", "lineHeight": 1}),
            html.Div([
                html.Div("大盘机制", style={"color": DIM, "fontSize": "13px",
                                           "letterSpacing": "0.1em",
                                           "textTransform": "uppercase"}),
                html.Div(
                    f"{regime.regime} · {style['zh']}",
                    style={"color": regime_color, "fontSize": "46px",
                           "fontWeight": 800, "lineHeight": 1.1,
                           "fontFamily": "monospace"}),
            ]),
            html.Div([
                html.Div("建议新增仓位倍率",
                         style={"color": DIM, "fontSize": "13px",
                                "textTransform": "uppercase"}),
                html.Div(f"× {regime.size_multiplier:.2f}",
                         style={"color": regime_color, "fontSize": "46px",
                                "fontWeight": 800, "fontFamily": "monospace"}),
            ], style={"marginLeft": "auto"}),
        ], style={"display": "flex", "gap": "24px", "alignItems": "center",
                  "marginBottom": "16px"}),
        html.Div([
            html.Div([
                html.Span(f"SPY ${regime.spy_price:,.2f}",
                          style={"color": TEXT, "fontSize": "15px",
                                 "fontWeight": 600, "marginRight": "16px"}),
                html.Span(f"52W 高 ${regime.spy_52w_high:,.2f}",
                          style={"color": DIM, "fontSize": "14px",
                                 "marginRight": "16px"}),
                html.Span(f"距高点 −{dd_pct:.2f}%",
                          style={"color": regime_color, "fontSize": "14px",
                                 "fontWeight": 700, "fontFamily": "monospace"}),
            ], style={"marginBottom": "8px"}),
            html.Div(regime.advice, style={"color": TEXT, "fontSize": "15px",
                                            "opacity": 0.9, "lineHeight": 1.6}),
        ]),
    ], style={"padding": "28px",
              "background": f"linear-gradient(135deg, {CARD} 0%, {CARD_HI} 100%)",
              "border": f"2px solid {regime_color}",
              "borderRadius": "16px", "marginBottom": "24px"})


# ── Section: action summary KPIs ──────────────────────────────────────────────


def _action_summary(signal) -> "html.Div":
    total_mv = signal.total_market_value
    total_cost = signal.total_cost_basis
    total_pnl = total_mv - total_cost
    pnl_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0.0
    pnl_color = GREEN if total_pnl >= 0 else RED

    return html.Div([
        html.H5("今日行动摘要", style={"color": TEXT, "marginBottom": "12px"}),
        dbc.Row([
            _kpi("总市值", f"${total_mv:,.0f}",
                 sub=f"{signal.n_positions} 只持仓", width=2),
            _kpi("累计盈亏", f"${total_pnl:+,.0f}", color=pnl_color,
                 sub=f"{pnl_pct:+.2f}%", width=2),
            _kpi("🔴 建议止损",
                 str(signal.n_stop_loss),
                 color=(RED if signal.n_stop_loss > 0 else DIM),
                 width=2),
            _kpi("🟠 建议止盈",
                 str(signal.n_take_profit),
                 color=(ORANGE if signal.n_take_profit > 0 else DIM),
                 width=2),
            _kpi("🔵 建议加仓",
                 str(signal.n_add),
                 color=(BLUE if signal.n_add > 0 else DIM),
                 width=2),
            _kpi("🟢 保持",
                 str(signal.n_hold),
                 color=GREEN, width=2),
        ], className="g-3"),
    ], style={"marginBottom": "24px"})


# ── Section: position action cards ────────────────────────────────────────────


def _position_card(action, note: str = "") -> "dbc.Col":
    style = ACTION_STYLE.get(action.action, ACTION_STYLE["HOLD"])
    color = style["color"]
    badge = f"{style['emoji']} {style['zh']}"

    cost_dd = action.cost_dd
    if cost_dd is not None:
        pnl_pct = cost_dd * 100
        pnl_usd = (action.current_price - action.avg_cost) * action.shares if action.avg_cost else 0.0
    else:
        pnl_pct = action.peak_dd * 100
        pnl_usd = 0.0
    pnl_color = GREEN if pnl_pct >= 0 else RED

    factor_line = None
    if action.factor_score:
        factor_line = html.Div([
            html.Span("因子 ", style={"color": DIM, "fontSize": "11px"}),
            html.Span(f"{action.factor_score.composite:.0f}",
                      style={"color": TEXT, "fontWeight": 700,
                             "fontSize": "13px", "fontFamily": "monospace"}),
            html.Span(
                f"  (动量 {action.factor_score.momentum_3m:.0f} · "
                f"趋势 {action.factor_score.trend_200d:.0f} · "
                f"RSI {action.factor_score.rsi_14:.0f})",
                style={"color": DIM, "fontSize": "11px"}
            ),
        ], style={"marginTop": "6px"})

    return dbc.Col([
        html.Div([
            # Header
            html.Div([
                html.Div([
                    html.Div(action.symbol, style={"color": TEXT,
                                                    "fontSize": "22px",
                                                    "fontWeight": 800,
                                                    "fontFamily": "monospace"}),
                    html.Div(note or action.note,
                             style={"color": DIM, "fontSize": "11px"}),
                ]),
                html.Div(badge, style={
                    "color": color, "fontSize": "12px", "fontWeight": 700,
                    "padding": "5px 12px", "border": f"1px solid {color}",
                    "borderRadius": "999px", "whiteSpace": "nowrap",
                }),
            ], style={"display": "flex",
                      "justifyContent": "space-between",
                      "alignItems": "flex-start", "marginBottom": "12px"}),

            # P&L
            html.Div([
                html.Span(f"{pnl_pct:+.2f}%",
                          style={"color": pnl_color, "fontSize": "26px",
                                 "fontWeight": 800, "fontFamily": "monospace"}),
                html.Span(f"  ${pnl_usd:+,.0f}",
                          style={"color": pnl_color, "fontSize": "13px",
                                 "marginLeft": "4px"}),
            ], style={"marginBottom": "10px"}),

            # Reason (the action explanation — this is the main UX win)
            html.Div(action.reason,
                     style={"color": TEXT, "fontSize": "13px", "opacity": 0.9,
                            "lineHeight": 1.5, "padding": "10px 12px",
                            "backgroundColor": BG, "borderRadius": "6px",
                            "borderLeft": f"3px solid {color}",
                            "marginBottom": "10px"}),

            # Details row
            html.Div([
                html.Div([html.Div("现价", style={"color": DIM, "fontSize": "10px"}),
                          html.Div(f"${action.current_price:,.2f}",
                                    style={"color": TEXT, "fontSize": "13px",
                                           "fontFamily": "monospace"})]),
                html.Div([html.Div("成本", style={"color": DIM, "fontSize": "10px"}),
                          html.Div(
                              f"${action.avg_cost:,.2f}" if action.avg_cost else "—",
                              style={"color": TEXT, "fontSize": "13px",
                                     "fontFamily": "monospace"})]),
                html.Div([html.Div("数量", style={"color": DIM, "fontSize": "10px"}),
                          html.Div(f"{action.shares:g}",
                                    style={"color": TEXT, "fontSize": "13px",
                                           "fontFamily": "monospace"})]),
                html.Div([html.Div("市值", style={"color": DIM, "fontSize": "10px"}),
                          html.Div(f"${action.market_value:,.0f}",
                                    style={"color": TEXT, "fontSize": "13px",
                                           "fontFamily": "monospace"})]),
            ], style={"display": "grid",
                      "gridTemplateColumns": "repeat(4, 1fr)",
                      "gap": "8px",
                      "paddingTop": "10px",
                      "borderTop": f"1px solid {BORDER}"}),
            factor_line if factor_line is not None else html.Div(),
        ], style={"padding": "16px", "backgroundColor": CARD,
                   "border": f"1px solid {BORDER}",
                   "borderLeft": f"4px solid {color}",
                   "borderRadius": "10px", "height": "100%"}),
    ], lg=6, md=12, className="mb-3")


def _positions_section(signal, notes: dict[str, str]) -> "html.Div":
    # Sort by action priority: STOP_LOSS > TAKE_PROFIT > ADD > HOLD
    ordered = sorted(
        signal.actions,
        key=lambda a: (ACTION_STYLE[a.action]["rank"], -a.market_value),
    )
    return html.Div([
        html.H5("各持仓诊断", style={"color": TEXT, "marginBottom": "12px"}),
        dbc.Row([_position_card(a, notes.get(a.symbol, "")) for a in ordered],
                className="g-0"),
    ], style={"marginBottom": "24px"})


# ── Section: buy candidates from scanner ──────────────────────────────────────


def _candidate_card(c) -> "dbc.Col":
    overlap_badge = None
    if c.overlap_with:
        overlap_badge = html.Div(
            f"⚠️ 已持有相似敞口 {', '.join(c.overlap_with)}",
            style={"color": YELLOW, "fontSize": "11px",
                   "fontStyle": "italic", "marginTop": "8px",
                   "padding": "6px 10px",
                   "backgroundColor": "rgba(250, 204, 21, 0.08)",
                   "border": f"1px solid {YELLOW}",
                   "borderRadius": "6px"},
        )

    return dbc.Col([
        html.Div([
            html.Div([
                html.Div(c.symbol, style={"color": TEXT, "fontSize": "22px",
                                          "fontWeight": 800,
                                          "fontFamily": "monospace"}),
                html.Div(f"#{c.factor.composite:.0f}",
                         style={"color": BLUE, "fontSize": "14px",
                                "fontWeight": 700, "marginLeft": "auto"}),
            ], style={"display": "flex", "alignItems": "center",
                      "marginBottom": "8px"}),
            html.Div(f"${c.current_price:,.2f}",
                     style={"color": TEXT, "fontSize": "15px",
                            "fontFamily": "monospace", "marginBottom": "10px"}),
            html.Div([
                html.Div([
                    html.Div(f"动量 {c.factor.momentum_3m:.0f}",
                             style={"fontSize": "11px", "color": DIM}),
                    html.Div(f"趋势 {c.factor.trend_200d:.0f}",
                             style={"fontSize": "11px", "color": DIM}),
                ], style={"flex": 1}),
                html.Div([
                    html.Div(f"回调 {c.factor.pullback:.0f}",
                             style={"fontSize": "11px", "color": DIM}),
                    html.Div(f"RSI {c.factor.rsi_14:.0f}",
                             style={"fontSize": "11px", "color": DIM}),
                ], style={"flex": 1}),
            ], style={"display": "flex",
                      "paddingTop": "8px",
                      "borderTop": f"1px solid {BORDER}"}),
            overlap_badge if overlap_badge is not None else html.Div(),
        ], style={"padding": "16px", "backgroundColor": CARD,
                   "border": f"1px solid {BORDER}",
                   "borderLeft": f"4px solid {BLUE}",
                   "borderRadius": "10px", "height": "100%"}),
    ], lg=4, md=6, sm=12, className="mb-3")


def _candidates_section(signal, candidates) -> "html.Div":
    if signal.regime.regime == "CRISIS":
        body = html.Div(
            "🔴 大盘处于 CRISIS 机制，不建议新增仓位，扫描器已跳过推荐。",
            style={"color": RED, "padding": "20px", "backgroundColor": CARD,
                   "border": f"1px solid {RED}", "borderRadius": "12px",
                   "textAlign": "center"},
        )
    elif not candidates:
        body = html.Div(
            "🔎 扫描完成 — 当前无符合条件的 BUY 候选（综合评分均未达 70 分）。"
            "建议保留现金，等待下一次机会。",
            style={"color": DIM, "padding": "20px", "backgroundColor": CARD,
                   "border": f"1px dashed {BORDER}", "borderRadius": "12px",
                   "textAlign": "center"},
        )
    else:
        body = dbc.Row([_candidate_card(c) for c in candidates], className="g-0")

    return html.Div([
        html.Div([
            html.H5("市场扫描 — 推荐加仓候选",
                    style={"color": TEXT, "display": "inline-block",
                           "marginBottom": 0}),
            html.Span(f"  (top {len(candidates)})",
                      style={"color": DIM, "fontSize": "13px",
                             "marginLeft": "8px"}),
        ], style={"marginBottom": "12px"}),
        body,
    ], style={"marginBottom": "24px"})


# ── Section: explainer ────────────────────────────────────────────────────────


def _load_fill_history(limit: int = 30) -> list[dict]:
    """Return the last N fill records (newest first). Empty list if absent."""
    if not FILL_HISTORY_PATH.exists():
        return []
    records: list[dict] = []
    try:
        with FILL_HISTORY_PATH.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return list(reversed(records[-limit:]))


def _fill_history_section() -> "html.Div":
    """Read-only view of recorded fills from data/fill_history.jsonl.

    Fills are written by `scripts/record_fill.py`. Displaying them here closes
    the loop: the operator sees the Feishu action → records the fill via CLI →
    the dashboard confirms the new shares / avg_cost without a page refresh
    cycle. Read-only on purpose — all writes must go through the CLI for atomic
    writes + audit trail.
    """
    records = _load_fill_history(limit=30)
    header = html.H5(
        "最近成交记录 (fill_history)",
        style={"color": TEXT, "marginBottom": "12px"},
    )
    hint = html.Div(
        f"通过 `python scripts/record_fill.py <SYMBOL> --buy/--sell N --price P` 追加;"
        f"本面板只读,最近 30 条(共 {len(records)} 条已显示)。",
        style={"color": DIM, "fontSize": "12px", "marginBottom": "12px"},
    )
    if not records:
        return html.Div([
            header, hint,
            html.Div(
                "暂无记录 — 还没有通过 record_fill.py 登记过成交。",
                style={"color": DIM, "fontSize": "13px",
                       "padding": "20px", "backgroundColor": CARD,
                       "border": f"1px solid {BORDER}",
                       "borderRadius": "12px", "textAlign": "center"},
            ),
        ], style={"marginBottom": "24px"})

    action_color = {"BUY": GREEN, "OPEN": BLUE, "SELL": ORANGE}
    rows = []
    for r in records:
        action = (r.get("action") or "").upper()
        color = action_color.get(action, TEXT)
        sym = r.get("symbol", "?")
        qty = r.get("qty")
        price = r.get("price")
        prior_shares = r.get("prior_shares")
        new_shares = r.get("new_shares")
        new_avg_cost = r.get("new_avg_cost")
        realized_pnl = r.get("realized_pnl")
        ts = r.get("ts", "")
        note = r.get("note") or ""

        pnl_cell = "—"
        if realized_pnl is not None and realized_pnl != 0:
            pnl_color = GREEN if realized_pnl > 0 else RED
            pnl_cell = html.Span(f"${realized_pnl:+,.2f}",
                                 style={"color": pnl_color})

        rows.append(html.Tr([
            html.Td(ts[:19].replace("T", " "),
                    style={"color": DIM, "fontSize": "12px",
                           "padding": "10px 8px"}),
            html.Td(sym, style={"color": TEXT, "fontWeight": 600,
                                "padding": "10px 8px"}),
            html.Td(action, style={"color": color, "fontWeight": 600,
                                   "padding": "10px 8px"}),
            html.Td(f"{qty:g}" if qty is not None else "",
                    style={"color": TEXT, "padding": "10px 8px",
                           "textAlign": "right"}),
            html.Td(f"${price:.2f}" if price is not None else "",
                    style={"color": TEXT, "padding": "10px 8px",
                           "textAlign": "right"}),
            html.Td(
                f"{prior_shares:g} → {new_shares:g}"
                if prior_shares is not None and new_shares is not None
                else "",
                style={"color": DIM, "fontSize": "12px",
                       "padding": "10px 8px", "textAlign": "right"},
            ),
            html.Td(
                f"${new_avg_cost:.2f}" if new_avg_cost is not None else "",
                style={"color": TEXT, "padding": "10px 8px",
                       "textAlign": "right"},
            ),
            html.Td(pnl_cell, style={"padding": "10px 8px",
                                      "textAlign": "right"}),
            html.Td(note, style={"color": DIM, "fontSize": "12px",
                                  "padding": "10px 8px",
                                  "maxWidth": "280px",
                                  "whiteSpace": "normal"}),
        ], style={"borderBottom": f"1px solid {BORDER}"}))

    head_cells = ["时间 (UTC)", "代码", "动作", "数量", "成交价",
                  "仓位变化", "新成本基", "已实现盈亏", "备注"]
    thead = html.Thead(html.Tr([
        html.Th(c, style={"color": DIM, "fontSize": "12px",
                           "textTransform": "uppercase",
                           "letterSpacing": "0.06em",
                           "padding": "12px 8px",
                           "textAlign": ("right" if c in {"数量", "成交价",
                                                          "仓位变化",
                                                          "新成本基",
                                                          "已实现盈亏"} else "left"),
                           "borderBottom": f"1px solid {BORDER}"})
        for c in head_cells
    ]))
    table = html.Table(
        [thead, html.Tbody(rows)],
        style={"width": "100%", "borderCollapse": "collapse",
               "backgroundColor": CARD, "border": f"1px solid {BORDER}",
               "borderRadius": "12px", "overflow": "hidden"},
    )
    return html.Div([header, hint, table], style={"marginBottom": "24px"})


def _explainer() -> "html.Div":
    md = (
        "**这个工作台做什么？**\n\n"
        "**1. 大盘机制**（顶部）\n"
        "- 基于 SPY 相对 52 周高点的回撤：**NORMAL / CAUTION / DEFENSIVE / CRISIS**\n"
        "- 每档映射到一个**仓位倍率**，告诉你现在新增仓位应该缩放到多少\n\n"
        "**2. 持仓诊断**（每只 4 种动作）\n"
        f"- 🔴 **止损**：相对成本亏损 ≥ {DEFAULT_STOP_THRESHOLD * 100:.0f}%，硬性离场\n"
        f"- 🟠 **止盈**：盈利 ≥ {DEFAULT_TAKE_PROFIT_THRESHOLD * 100:.0f}% **且**动量拐头（RSI 超买 / 3 月动量分位 < 50）\n"
        f"- 🔵 **加仓**：大盘非危机 + 因子综合评分 ≥ {DEFAULT_ADD_SCORE_THRESHOLD:.0f} + 未到止盈区\n"
        "- 🟢 **保持**：以上都不触发\n\n"
        "**3. 市场扫描**\n"
        "- 对 watchlist（ETF + 大盘股 + 行业 ETF）计算同一套因子评分\n"
        "- 过滤你已持有的名字；对敞口重叠的候选扣分（如你已有 VOO 时 VTI 扣 15 分）\n"
        "- 返回分数 ≥ 70 的 top 5\n\n"
        "**因子计算**\n"
        "- **动量 (momentum_3m)**：3 个月价格变化，通过 logistic 映射到 0-100\n"
        "- **趋势 (trend_200d)**：现价 / 200 日均线，越高越强\n"
        "- **回调 (pullback)**：距 20 日高点的回撤，轻微回调得高分（入场时机好）\n"
        "- **RSI-14**：以 60 为最佳，过高过低都减分\n"
        "- 权重：动量 35% + 趋势 35% + 回调 20% + RSI 10%"
    )
    return html.Div([
        html.H5("使用说明", style={"color": TEXT, "marginBottom": "12px"}),
        dcc.Markdown(md, style={"color": TEXT, "fontSize": "13px",
                                 "lineHeight": 1.75, "padding": "20px",
                                 "backgroundColor": CARD,
                                 "border": f"1px solid {BORDER}",
                                 "borderRadius": "12px"}),
    ], style={"marginBottom": "24px"})


# ── App build ─────────────────────────────────────────────────────────────────


def build_app() -> "dash.Dash":
    if not _DASH_AVAILABLE:
        raise RuntimeError("dash + plotly + dash-bootstrap-components required")

    state = _evaluate_all()

    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.CYBORG,
                              "https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap"],
        title="Operator · Nasdaq Millionaire",
        suppress_callback_exceptions=True,
    )

    if state.get("empty"):
        app.layout = dbc.Container([
            html.H1("Operator Dashboard", style={"color": TEXT}),
            html.P("data/current_positions.json 为空或不存在",
                   style={"color": DIM}),
        ], style={"backgroundColor": BG, "minHeight": "100vh", "padding": "40px"})
        return app

    if "error" in state:
        app.layout = dbc.Container([
            html.H1("Operator Dashboard", style={"color": TEXT}),
            html.P(state["error"], style={"color": RED}),
        ], style={"backgroundColor": BG, "minHeight": "100vh", "padding": "40px"})
        return app

    signal = state["signal"]
    candidates = state["candidates"]
    notes = state["position_notes"]

    header = html.Div([
        html.Div([
            html.H2("投资组合运营台", style={"color": TEXT, "margin": 0,
                                           "fontWeight": 800}),
            _liveness_badge(),
        ], style={"display": "flex", "alignItems": "center",
                  "justifyContent": "space-between"}),
        html.Div(f"数据时间 {state['as_of']} · "
                 "LaunchAgent 保持运行 · 大盘机制 + 持仓 4 向诊断 + 市场扫描",
                 style={"color": DIM, "fontSize": "13px",
                        "marginTop": "4px"}),
    ], style={"marginBottom": "20px"})

    layout = dbc.Container([
        header,
        _regime_banner(signal),
        _action_summary(signal),
        _positions_section(signal, notes),
        _candidates_section(signal, candidates),
        _fill_history_section(),
        _explainer(),
    ], fluid=True, style={
        "backgroundColor": BG, "minHeight": "100vh",
        "padding": "28px 36px", "maxWidth": "1440px",
        "fontFamily": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
    })

    app.layout = layout
    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8060)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    app = build_app()
    logger.info("Operator dashboard → http://127.0.0.1:%d", args.port)
    app.run(host="127.0.0.1", port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
