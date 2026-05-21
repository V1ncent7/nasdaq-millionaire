"""Nasdaq Millionaire — Analytics Dashboard.

Plotly + Dash professional dark-theme dashboard covering:
  - Strategy Performance (equity curve, monthly heatmap, rolling Sharpe)
  - Risk Analysis (underwater drawdown, VaR/CVaR, return distribution)
  - Signal Quality (IC time-series, score decile hit-rates)
  - Holdings & Trades (turnover, per-trade P&L distribution)

Usage:
    python dashboard.py                              # loads sample/backtest data
    python dashboard.py --port 8050 --debug         # custom port + hot-reload

Data sources (auto-discovered in priority order):
  1. out/backtest/*.csv  — most recent backtest signals CSV
  2. data/portfolio_history.parquet — live portfolio snapshots
  3. Synthetic demo data (fallback)
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

# Load .env before anything else touches os.environ
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Theme ─────────────────────────────────────────────────────────────────────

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

# ── Optional dependency check ─────────────────────────────────────────────────

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.express as px
    import dash
    from dash import dcc, html, Input, Output, State
    import dash_bootstrap_components as dbc
    _DASH_AVAILABLE = True
except ImportError:
    _DASH_AVAILABLE = False

try:
    from portfolio_tab import build_portfolio_tab, register_portfolio_callbacks
    _PORTFOLIO_AVAILABLE = True
except ImportError:
    _PORTFOLIO_AVAILABLE = False

try:
    from ml_insights_tab import build_ml_insights_tab, register_ml_insights_callbacks
    _ML_INSIGHTS_AVAILABLE = True
except ImportError:
    _ML_INSIGHTS_AVAILABLE = False

try:
    from live_ops_tab import build_live_ops_tab, register_live_ops_callbacks
    _LIVE_OPS_AVAILABLE = True
except ImportError:
    _LIVE_OPS_AVAILABLE = False


# ── Chart helpers ─────────────────────────────────────────────────────────────

def _layout(**kwargs) -> "go.Layout":
    """Base Plotly layout with dark theme."""
    defaults = dict(
        paper_bgcolor=BG,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, family="JetBrains Mono, monospace", size=12),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER),
        margin=dict(l=60, r=20, t=48, b=40),
        colorway=[BLUE, GREEN, RED, GOLD, PURPLE, "#f0883e"],
    )
    defaults.update(kwargs)
    return go.Layout(**defaults)


def create_equity_curve(
    portfolio_returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    title: str = "Strategy vs. Benchmark",
) -> "go.Figure":
    """Equity curve with shaded drawdown panel.

    Args:
        portfolio_returns: Daily strategy returns (fraction, e.g. 0.01 = +1%).
        benchmark_returns: Optional benchmark daily returns (same format).
    """
    port_cum = (1 + portfolio_returns).cumprod()
    port_peak = port_cum.cummax()
    port_dd = (port_cum - port_peak) / port_peak

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28],
        subplot_titles=[title, "Drawdown"],
    )

    # Strategy equity curve
    fig.add_trace(go.Scatter(
        x=port_cum.index, y=port_cum.values,
        name="Strategy",
        line=dict(color=GREEN, width=2),
    ), row=1, col=1)

    # Benchmark
    if benchmark_returns is not None and not benchmark_returns.empty:
        bench_cum = (1 + benchmark_returns.reindex(portfolio_returns.index, method="ffill").fillna(0)).cumprod()
        fig.add_trace(go.Scatter(
            x=bench_cum.index, y=bench_cum.values,
            name="Benchmark",
            line=dict(color=BLUE, width=1.5, dash="dot"),
        ), row=1, col=1)

    # Drawdown fill
    fig.add_trace(go.Scatter(
        x=port_dd.index, y=port_dd.values * 100,
        fill="tozeroy",
        fillcolor="rgba(248,81,73,0.25)",
        line=dict(color=RED, width=1),
        name="Drawdown",
        showlegend=False,
    ), row=2, col=1)

    # Max drawdown annotation
    max_dd_idx = port_dd.idxmin()
    max_dd_val = port_dd.min()
    if max_dd_val < -0.01:
        fig.add_annotation(
            x=max_dd_idx, y=max_dd_val * 100 - 0.5,
            text=f"Max DD: {max_dd_val:.1%}",
            showarrow=True, arrowhead=2, arrowcolor=RED,
            font=dict(color=RED, size=10),
            row=2, col=1,
        )

    # KPI text box
    total_ret = port_cum.iloc[-1] - 1
    ann_ret = (1 + portfolio_returns.mean()) ** 252 - 1
    sharpe = (portfolio_returns.mean() * 252) / (portfolio_returns.std() * 252 ** 0.5) if portfolio_returns.std() > 0 else 0
    fig.add_annotation(
        x=0.01, y=0.97, xref="paper", yref="paper",
        text=(
            f"  Return: {total_ret:+.1%}  |  "
            f"Ann: {ann_ret:+.1%}  |  "
            f"Sharpe: {sharpe:.2f}  |  "
            f"Max DD: {max_dd_val:.1%}  "
        ),
        showarrow=False,
        font=dict(size=12, color=GOLD),
        bgcolor="rgba(22,27,34,0.85)",
        bordercolor=BORDER,
        xanchor="left",
    )

    fig.update_layout(_layout(height=560, hovermode="x unified",
                               showlegend=True,
                               legend=dict(orientation="h", y=1.04, x=0.5, xanchor="center")))
    fig.update_yaxes(title_text="Cumulative Return", row=1, col=1)
    fig.update_yaxes(title_text="DD %", ticksuffix="%", row=2, col=1)
    return fig


def create_monthly_heatmap(returns: pd.Series) -> "go.Figure":
    """Monthly returns heatmap — year × month grid with annual totals."""
    monthly = returns.resample("M").apply(lambda x: (1 + x).prod() - 1) * 100
    df = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "ret": monthly.values,
    })
    pivot = df.pivot(index="year", columns="month", values="ret")
    pivot.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    annual = returns.resample("Y").apply(lambda x: (1 + x).prod() - 1) * 100
    annual.index = annual.index.year
    pivot["Annual"] = pivot.index.map(annual)

    colorscale = [
        [0.0, RED],
        [0.35, "#3d1520"],
        [0.5, CARD],
        [0.65, "#1a3320"],
        [1.0, GREEN],
    ]

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=[str(y) for y in pivot.index],
        colorscale=colorscale,
        zmid=0,
        text=[[f"{v:+.1f}%" if not np.isnan(v) else "" for v in row] for row in pivot.values],
        texttemplate="%{text}",
        textfont=dict(size=10, color=TEXT),
        hovertemplate="<b>%{y} %{x}</b><br>%{z:.2f}%<extra></extra>",
        colorbar=dict(title="Return %", ticksuffix="%",
                      bgcolor=CARD, outlinecolor=BORDER,
                      tickfont=dict(color=TEXT)),
    ))
    fig.update_layout(_layout(
        title="Monthly Returns (%)",
        height=max(280, len(pivot) * 42 + 100),
    ))
    fig.update_xaxes(side="top")
    fig.update_yaxes(autorange="reversed")
    return fig


def create_underwater_plot(returns: pd.Series) -> "go.Figure":
    """Underwater drawdown curve with top-5 worst periods annotated."""
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.values * 100,
        fill="tozeroy",
        fillcolor="rgba(248,81,73,0.3)",
        line=dict(color=RED, width=1.2),
        name="Drawdown",
        hovertemplate="%{x|%Y-%m-%d}<br>DD: %{y:.2f}%<extra></extra>",
    ))

    # Annotate top-5 worst troughs
    periods = _find_dd_periods(dd)
    colors = [RED, "#f0883e", GOLD, BLUE, PURPLE]
    for i, p in enumerate(periods[:5]):
        fig.add_annotation(
            x=p["trough_date"],
            y=p["max_dd"] * 100 - 0.3,
            text=f"{p['max_dd']:.1%}<br>{p['days']}d",
            showarrow=True, arrowhead=2,
            arrowcolor=colors[i],
            font=dict(color=colors[i], size=9),
        )

    stats_text = (
        f"Max DD: {dd.min():.1%}  |  "
        f"Avg DD: {dd[dd < 0].mean():.1%}  |  "
        f"Current: {dd.iloc[-1]:.1%}"
    )
    fig.add_annotation(
        x=0.99, y=0.04, xref="paper", yref="paper",
        text=stats_text, showarrow=False,
        font=dict(size=11, color=TEXT),
        bgcolor="rgba(22,27,34,0.85)", bordercolor=BORDER,
        xanchor="right",
    )
    fig.update_layout(_layout(
        title="Underwater Drawdown Curve",
        height=320,
        showlegend=False,
        yaxis=dict(title="Drawdown %", ticksuffix="%", gridcolor=GRID),
    ))
    return fig


def create_rolling_sharpe(returns: pd.Series, window: int = 252) -> "go.Figure":
    """Rolling annualised Sharpe ratio with reference levels."""
    rs = (returns.rolling(window).mean() * 252) / (returns.rolling(window).std() * 252 ** 0.5)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rs.index, y=rs.values,
        name=f"Rolling {window}d Sharpe",
        line=dict(color=BLUE, width=2),
        fill="tozeroy",
        fillcolor="rgba(88,166,255,0.08)",
    ))
    for level, color, label in [(0, TEXT, "0"), (1, GREEN, "1.0"), (2, GOLD, "2.0")]:
        fig.add_hline(y=level, line_dash="dot", line_color=color,
                      annotation_text=label,
                      annotation_font_color=color,
                      annotation_position="right")
    fig.update_layout(_layout(title=f"Rolling {window}-Day Sharpe", height=300,
                               yaxis_title="Sharpe"))
    return fig


def create_var_chart(returns: pd.Series) -> "go.Figure":
    """Return distribution histogram with VaR/CVaR lines."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=returns.values * 100, nbinsx=80,
        marker_color=BLUE, opacity=0.75,
        name="Daily Returns",
    ))
    var95 = np.percentile(returns, 5) * 100
    cvar95 = returns[returns <= np.percentile(returns, 5)].mean() * 100

    fig.add_vline(x=var95, line_dash="dash", line_color=GOLD,
                  annotation_text=f"VaR 95%: {var95:.2f}%",
                  annotation_font_color=GOLD)
    fig.add_vline(x=cvar95, line_dash="dash", line_color=RED,
                  annotation_text=f"CVaR 95%: {cvar95:.2f}%",
                  annotation_font_color=RED)

    fig.update_layout(_layout(title="Return Distribution", height=300,
                               xaxis_title="Daily Return %",
                               yaxis_title="Frequency"))
    return fig


def create_ic_chart(signals_df: pd.DataFrame) -> "go.Figure":
    """Monthly IC (Information Coefficient) time-series from backtest signals."""
    if signals_df.empty or "quant_score" not in signals_df.columns:
        return go.Figure(layout=_layout(title="IC — No data"))

    signals_df = signals_df.copy()
    signals_df["date"] = pd.to_datetime(signals_df["date"])
    signals_df = signals_df.dropna(subset=["quant_score", "forward_return_20d"])

    from scipy.stats import spearmanr

    monthly_ic = []
    for period, grp in signals_df.groupby(pd.Grouper(key="date", freq="M")):
        if len(grp) < 5:
            continue
        ic_val, _ = spearmanr(grp["quant_score"], grp["forward_return_20d"])
        if not np.isnan(ic_val):
            monthly_ic.append({"date": period, "ic": ic_val})

    if not monthly_ic:
        return go.Figure(layout=_layout(title="IC — Insufficient data"))

    ic_df = pd.DataFrame(monthly_ic)
    colors = [GREEN if v > 0 else RED for v in ic_df["ic"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ic_df["date"], y=ic_df["ic"],
        marker_color=colors,
        name="Monthly IC",
    ))
    mean_ic = ic_df["ic"].mean()
    fig.add_hline(y=mean_ic, line_dash="dot", line_color=GOLD,
                  annotation_text=f"Mean IC: {mean_ic:.3f}",
                  annotation_font_color=GOLD)
    fig.add_hline(y=0, line_color=TEXT, line_width=0.5)
    fig.update_layout(_layout(title="Monthly Information Coefficient (IC)", height=300,
                               yaxis_title="IC (Spearman)"))
    return fig


def create_score_decile_chart(signals_df: pd.DataFrame) -> "go.Figure":
    """Hit-rate by quant score decile — validates score monotonicity."""
    if signals_df.empty or len(signals_df) < 20:
        return go.Figure(layout=_layout(title="Score Deciles — No data"))

    df = signals_df.dropna(subset=["quant_score", "forward_return_20d"]).copy()
    df["decile"] = pd.qcut(df["quant_score"], q=10, labels=False, duplicates="drop")
    grouped = df.groupby("decile").agg(
        hit_rate=("forward_return_20d", lambda x: (x > 0).mean() * 100),
        avg_return=("forward_return_20d", "mean"),
        n=("forward_return_20d", "count"),
    ).reset_index()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    bar_colors = [GREEN if r > 0 else RED for r in grouped["avg_return"]]
    fig.add_trace(go.Bar(
        x=grouped["decile"] + 1,
        y=grouped["hit_rate"],
        name="Hit Rate %",
        marker_color=bar_colors,
        opacity=0.8,
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=grouped["decile"] + 1,
        y=grouped["avg_return"],
        name="Avg Return %",
        mode="lines+markers",
        line=dict(color=GOLD, width=2),
        marker=dict(size=8),
    ), secondary_y=True)

    fig.add_hline(y=50, line_dash="dot", line_color=TEXT, secondary_y=False)
    fig.update_layout(_layout(title="Hit Rate & Avg Return by Score Decile", height=320))
    fig.update_xaxes(title_text="Score Decile (1=lowest, 10=highest)")
    fig.update_yaxes(title_text="Hit Rate %", secondary_y=False)
    fig.update_yaxes(title_text="Avg Return %", secondary_y=True)
    return fig


# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_dd_periods(dd: pd.Series) -> list[dict]:
    periods, in_dd, start, trough, trough_date = [], False, None, 0.0, None
    for date, val in dd.items():
        if val < 0 and not in_dd:
            in_dd, start, trough, trough_date = True, date, val, date
        elif val < 0 and in_dd:
            if val < trough:
                trough, trough_date = val, date
        elif val >= 0 and in_dd:
            in_dd = False
            periods.append({"start": start, "end": date, "trough_date": trough_date,
                            "max_dd": trough, "days": (date - start).days})
    if in_dd:
        periods.append({"start": start, "end": dd.index[-1], "trough_date": trough_date,
                        "max_dd": trough, "days": (dd.index[-1] - start).days})
    return sorted(periods, key=lambda p: p["max_dd"])


_KPI_TOOLTIPS: dict[str, str] = {
    "Total Return": "从建仓至今的总投资回报率",
    "Ann. Return": "按年化计算的投资回报率，便于与其他投资比较",
    "Sharpe Ratio": "每承受1单位风险获得的超额回报。>1.0为好，>2.0为优秀",
    "Max Drawdown": "从最高点到最低点的最大回撤幅度，衡量最坏情况的亏损",
    "Calmar Ratio": "年化回报与最大回撤之比。>1.0表示回报超过最大风险",
    "Volatility": "回报率的波动幅度。越低越稳定",
}


def _get_watchlist_symbols() -> list[str]:
    """Load watchlist tickers from config/settings.yaml, falling back to a
    small default list if config can't be loaded."""
    try:
        import yaml
        cfg_path = Path(__file__).parent / "config" / "settings.yaml"
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f)
            return [w["symbol"] for w in cfg.get("watchlist", []) if "symbol" in w]
    except Exception as e:
        logger.warning(f"Failed to load watchlist from config: {e}")
    return ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA", "SPY", "QQQ"]


def _make_kpi_card(label: str, value: str, color: str = TEXT) -> "dbc.Card":
    tooltip_text = _KPI_TOOLTIPS.get(label, "")
    tip_id = f"dash-kpi-tip-{label.replace(' ', '-').replace('.', '')}"
    card_body = [
        html.Div([
            html.P(label, style={
                "fontSize": "11px", "color": TEXT, "marginBottom": "4px",
                "textTransform": "uppercase", "letterSpacing": "0.05em",
                "display": "inline",
            }),
            html.Span(" ℹ️", id=tip_id, style={"cursor": "pointer", "fontSize": "9px"}) if tooltip_text else None,
            dbc.Tooltip(tooltip_text, target=tip_id, placement="top",
                        style={"fontSize": "11px"}) if tooltip_text else None,
        ]),
        html.H4(value, style={
            "color": color, "margin": 0, "fontWeight": 700,
            "fontFamily": "JetBrains Mono, monospace",
        }),
    ]
    return dbc.Card(dbc.CardBody([c for c in card_body if c is not None]),
                    style={"backgroundColor": CARD, "border": f"1px solid {BORDER}",
                           "borderRadius": "8px"})


def _load_backtest_signals() -> pd.DataFrame:
    """Load the most recent backtest CSV from out/backtest/."""
    bt_dir = Path("out/backtest")
    if not bt_dir.exists():
        return pd.DataFrame()
    csvs = sorted(bt_dir.glob("backtest_*.csv"))
    if not csvs:
        return pd.DataFrame()
    try:
        df = pd.read_csv(csvs[-1])
        logger.info(f"Loaded backtest signals: {csvs[-1].name} ({len(df)} rows)")
        return df
    except Exception as e:
        logger.warning(f"Failed to load backtest CSV: {e}")
        return pd.DataFrame()


def _load_real_portfolio_returns() -> tuple[pd.Series, bool]:
    """Load real portfolio returns from backtest-generated parquet file.

    Returns (returns_series, is_real).
    is_real=False means we fell back to synthetic demo data.
    """
    portfolio_path = Path("data/portfolio_history.parquet")
    if portfolio_path.exists():
        try:
            df = pd.read_parquet(portfolio_path)
            if "strategy" in df.columns and len(df) >= 10:
                rets = df["strategy"].dropna()
                logger.info(f"Loaded real portfolio returns: {len(rets)} bars from {portfolio_path}")
                return rets, True
        except Exception as e:
            logger.warning(f"Failed to load portfolio_history.parquet: {e}")

    # Fallback: synthetic demo — clearly labelled in the UI
    logger.info("No real portfolio data found — using synthetic demo (run a backtest first)")
    rng = np.random.default_rng(42)
    daily_vol = 0.015
    # Deliberately conservative Sharpe=0.7 for demo (not misleadingly optimistic)
    daily_drift = 0.7 * daily_vol / (252 ** 0.5)
    n_days = 756
    rets = rng.normal(daily_drift, daily_vol, n_days)
    dates = pd.date_range(end=datetime.today(), periods=n_days, freq="B")
    return pd.Series(rets, index=dates, name="strategy"), False


# ── Dash App ──────────────────────────────────────────────────────────────────

def create_app(
    portfolio_returns: Optional[pd.Series] = None,
    benchmark_returns: Optional[pd.Series] = None,
    signals_df: Optional[pd.DataFrame] = None,
) -> "dash.Dash":
    """Create the Dash analytics dashboard application.

    Args:
        portfolio_returns: Daily portfolio returns (will use synthetic demo if None).
        benchmark_returns: Daily benchmark returns (optional).
        signals_df: Backtest signals DataFrame (loaded from CSV if None).
    """
    if not _DASH_AVAILABLE:
        raise ImportError(
            "Dashboard requires: pip install dash dash-bootstrap-components plotly"
        )

    # ── Data sources ──
    is_demo = False
    if portfolio_returns is None or portfolio_returns.empty:
        portfolio_returns, is_real = _load_real_portfolio_returns()
        is_demo = not is_real
        if benchmark_returns is None and is_demo:
            # Synthetic benchmark only when portfolio is also synthetic
            rng = np.random.default_rng(99)
            daily_vol = 0.015
            daily_drift = 0.7 * daily_vol / (252 ** 0.5)
            bm_rets = rng.normal(daily_drift, daily_vol, len(portfolio_returns))
            benchmark_returns = pd.Series(
                bm_rets,
                index=portfolio_returns.index,
                name="benchmark",
            )

    if signals_df is None:
        signals_df = _load_backtest_signals()

    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
        suppress_callback_exceptions=True,
        title="Nasdaq Millionaire — Analytics",
    )

    # ── KPI computation ──
    total_ret = (1 + portfolio_returns).prod() - 1
    ann_ret = (1 + portfolio_returns.mean()) ** 252 - 1
    vol = portfolio_returns.std() * 252 ** 0.5
    sharpe = (portfolio_returns.mean() * 252) / vol if vol > 0 else 0
    cum = (1 + portfolio_returns).cumprod()
    max_dd = ((cum - cum.cummax()) / cum.cummax()).min()
    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0

    kpi_data = [
        ("Total Return", f"{total_ret:+.1%}", GREEN if total_ret > 0 else RED),
        ("Ann. Return", f"{ann_ret:+.1%}", GREEN if ann_ret > 0 else RED),
        ("Sharpe Ratio", f"{sharpe:.2f}", GREEN if sharpe > 1 else (GOLD if sharpe > 0 else RED)),
        ("Max Drawdown", f"{max_dd:.1%}", RED),
        ("Calmar Ratio", f"{calmar:.2f}", GREEN if calmar > 0.5 else GOLD),
        ("Volatility", f"{vol:.1%}", TEXT),
    ]

    # ── Demo-mode banner (shown only when real backtest data not available) ──
    demo_banner = dbc.Alert(
        [
            html.Strong("⚠ 演示模式"),
            html.Span(
                " — 当前展示的是合成模拟数据，非真实回测结果。"
                "请先运行: python main.py --backtest 生成真实策略表现数据。",
                style={"fontSize": "13px"},
            ),
        ],
        color="warning",
        dismissable=True,
        style={"marginTop": "8px", "fontSize": "13px"},
        is_open=is_demo,
    ) if is_demo else html.Div()

    # ── Layout ──
    app.layout = dbc.Container([
        demo_banner,
        dbc.Row([
            dbc.Col([
                html.H2("Nasdaq Millionaire", style={"color": GOLD, "fontWeight": 700, "margin": 0}),
                html.P("Quantitative Analytics Dashboard",
                       style={"color": TEXT, "fontSize": "12px", "margin": "2px 0 0 0"}),
            ], width=6),
            dbc.Col([
                dcc.Dropdown(
                    id="time-range",
                    options=[
                        {"label": "3M", "value": 63},
                        {"label": "6M", "value": 126},
                        {"label": "1Y", "value": 252},
                        {"label": "2Y", "value": 504},
                        {"label": "ALL", "value": 9999},
                    ],
                    value=252,
                    clearable=False,
                    style={"backgroundColor": CARD, "border": f"1px solid {BORDER}"},
                ),
            ], width=2, className="d-flex align-items-center"),
        ], className="py-3", style={"borderBottom": f"1px solid {BORDER}"}),

        # Headline KPI cards (always visible)
        dbc.Row([
            dbc.Col(_make_kpi_card(label, val, color), width=3)
            for label, val, color in kpi_data[:3]  # Total Return, Ann Return, Max DD
        ], className="my-3"),

        # Advanced metrics (collapsible)
        html.Div([
            dbc.Button("📈 高级指标", id="toggle-advanced-metrics",
                       size="sm", color="link",
                       style={"fontSize": "11px", "color": BLUE, "padding": 0}),
            dbc.Collapse(
                dbc.Row([
                    dbc.Col(_make_kpi_card(label, val, color), width=4)
                    for label, val, color in kpi_data[3:]  # Sharpe, Calmar, Volatility
                ], className="mt-2"),
                id="advanced-metrics-collapse",
                is_open=False,
            ),
        ], className="mb-3"),

        # Tabs
        dbc.Tabs([
            dbc.Tab(label="投资组合", tab_id="portfolio", label_style={"color": TEXT}),
            dbc.Tab(label="策略回测", tab_id="perf", label_style={"color": TEXT}),
            dbc.Tab(label="风险分析", tab_id="risk", label_style={"color": TEXT}),
            dbc.Tab(label="信号质量", tab_id="signal", label_style={"color": TEXT}),
            dbc.Tab(label="ML 洞察", tab_id="ml_insights", label_style={"color": GOLD}),
            dbc.Tab(label="实时退出", tab_id="live_ops", label_style={"color": BLUE}),
        ], id="tabs", active_tab="portfolio",
           style={"borderBottom": f"1px solid {BORDER}"}),

        # Portfolio tab — pre-rendered and always alive (hidden via CSS on tab switch)
        html.Div(
            build_portfolio_tab() if _PORTFOLIO_AVAILABLE else html.P("模块不可用", style={"color": TEXT}),
            id="portfolio-tab-container",
            className="mt-3",
        ),

        # ML Insights tab — pre-rendered so callback IDs resolve; hidden via CSS when inactive
        html.Div(
            (build_ml_insights_tab(_get_watchlist_symbols())
             if _ML_INSIGHTS_AVAILABLE
             else html.P("模块不可用", style={"color": TEXT})),
            id="ml-insights-tab-container",
            className="mt-3",
            style={"display": "none"},
        ),

        # Live-Ops tab — pre-rendered (eager evaluate_breadth call + VIX fetch)
        html.Div(
            (build_live_ops_tab() if _LIVE_OPS_AVAILABLE
             else html.P("模块不可用", style={"color": TEXT})),
            id="live-ops-tab-container",
            className="mt-3",
            style={"display": "none"},
        ),

        # Other tabs — rendered on demand
        html.Div(id="tab-content", className="mt-3"),

    ], fluid=True, style={"backgroundColor": BG, "minHeight": "100vh", "padding": "0 24px"})

    # ── Callbacks ──

    # Toggle advanced metrics collapse
    @app.callback(
        Output("advanced-metrics-collapse", "is_open"),
        Input("toggle-advanced-metrics", "n_clicks"),
        State("advanced-metrics-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_advanced(n_clicks, is_open):
        return not is_open

    # Tab switch: show/hide portfolio + ml-insights + live-ops (persists state),
    # render others on demand
    @app.callback(
        Output("portfolio-tab-container", "style"),
        Output("ml-insights-tab-container", "style"),
        Output("live-ops-tab-container", "style"),
        Output("tab-content", "children"),
        Input("tabs", "active_tab"),
        Input("time-range", "value"),
    )
    def render_tab(active_tab: str, n_days: int):
        rets = portfolio_returns.iloc[-min(n_days, len(portfolio_returns)):]
        bench = (benchmark_returns.iloc[-min(n_days, len(benchmark_returns)):]
                 if benchmark_returns is not None else None)

        # Portfolio tab: show pre-rendered container, hide others
        if active_tab == "portfolio":
            return {"display": "block"}, {"display": "none"}, {"display": "none"}, []

        # ML Insights tab: show pre-rendered container, hide others
        if active_tab == "ml_insights":
            return {"display": "none"}, {"display": "block"}, {"display": "none"}, []

        # Live-Ops tab: show pre-rendered container, hide others
        if active_tab == "live_ops":
            return {"display": "none"}, {"display": "none"}, {"display": "block"}, []

        # Hide all pre-rendered containers, render the requested tab

        if active_tab == "perf":
            content = [
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=create_equity_curve(rets, bench),
                                     config={"displayModeBar": False}), width=12),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=create_monthly_heatmap(rets),
                                     config={"displayModeBar": False}), width=6),
                    dbc.Col(dcc.Graph(figure=create_rolling_sharpe(rets),
                                     config={"displayModeBar": False}), width=6),
                ]),
            ]
            return {"display": "none"}, {"display": "none"}, {"display": "none"}, content

        if active_tab == "risk":
            content = [
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=create_underwater_plot(rets),
                                     config={"displayModeBar": False}), width=12),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=create_var_chart(rets),
                                     config={"displayModeBar": False}), width=12),
                ]),
            ]
            return {"display": "none"}, {"display": "none"}, {"display": "none"}, content

        if active_tab == "signal":
            content = [
                # Model limitations disclaimer
                dbc.Alert([
                    html.Strong("⚠ 模型局限性声明  "),
                    html.Span(
                        "量化模型在低波动和市场转折期预测能力下降。"
                        "历史表现不代表未来收益。"
                        "本系统最适合作为风险筛选工具，而非精确的买卖信号。",
                    ),
                ], color="warning", dismissable=True, style={
                    "fontSize": "12px",
                    "fontFamily": "JetBrains Mono, monospace",
                    "backgroundColor": "#1c1c00",
                    "border": f"1px solid {GOLD}",
                    "color": GOLD,
                }),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=create_ic_chart(signals_df),
                                     config={"displayModeBar": False}), width=12),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=create_score_decile_chart(signals_df),
                                     config={"displayModeBar": False}), width=12),
                ]),
            ]
            return {"display": "none"}, {"display": "none"}, {"display": "none"}, content

        return {"display": "none"}, {"display": "none"}, {"display": "none"}, [html.P("请选择上方标签页", style={"color": TEXT})]

    if _PORTFOLIO_AVAILABLE:
        register_portfolio_callbacks(app)

    if _ML_INSIGHTS_AVAILABLE:
        register_ml_insights_callbacks(app)

    if _LIVE_OPS_AVAILABLE:
        register_live_ops_callbacks(app)

    return app


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    parser = argparse.ArgumentParser(description="Nasdaq Millionaire Dashboard")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if not _DASH_AVAILABLE:
        print("Dashboard dependencies missing. Install with:")
        print("  pip install dash dash-bootstrap-components plotly")
        sys.exit(1)

    app = create_app()
    print(f"\nDashboard running at http://localhost:{args.port}\n")
    app.run(debug=args.debug, port=args.port)


if __name__ == "__main__":
    main()
