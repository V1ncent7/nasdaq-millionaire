"""ML Insights Tab for the Dash workspace.

Renders v9 LightGBM ensemble model internals, live cross-sectional ranks,
and walk-forward backtest results.

Three sub-sections:
    A. 模型洞察  — SHAP & feature importance per horizon, regime weights, CV IC
    B. 横截面排名 — today's watchlist ranks (yfinance, button-triggered)
    C. 走行式回测 — equity curve + quintile analysis from wf_ml_*.csv

Design notes:
- The v9 model pickle uses numpy._core (numpy 2.x). A compat unpickler remaps
  to numpy.core so older numpy installs still load the payload. The same shim
  lives in src/ml/predictor.py — kept separate here to avoid import cycles.
- Cross-sectional rank compute is lazy (button click only) because yfinance
  downloads for the watchlist take seconds.
- Walk-forward CSV is optional; when missing, the section renders an alert
  with the exact CLI command to generate it.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Theme tokens — kept in sync with dashboard.py so charts match the rest of
# the workspace. If dashboard.py changes these, update here too.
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
    import dash
    from dash import dcc, html, Input, Output, State, dash_table
    import dash_bootstrap_components as dbc
    _DASH_AVAILABLE = True
except ImportError:
    _DASH_AVAILABLE = False


MODEL_PATH = Path(__file__).parent / "models" / "lgbm_ensemble_v9.pkl"
BACKTEST_DIR = Path(__file__).parent / "out" / "backtest"


# ── Model payload loader (numpy 2.x → 1.x compat) ────────────────────────────

class _NumpyCompatUnpickler(pickle.Unpickler):
    """Remaps `numpy._core.*` references (numpy 2.x pickles) to `numpy.core.*`
    so models pickled on one numpy major can load on the other."""

    def find_class(self, module: str, name: str):
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core")
        return super().find_class(module, name)


@dataclass(frozen=True)
class HorizonInsights:
    """Snapshot of one horizon's model metadata extracted from the v9 payload."""

    horizon: int
    feature_names: list[str]
    feature_importance: dict[str, float]
    shap_importance: dict[str, float]
    cv_ic: float
    cv_ic_std: float
    cv_ic_sharpe: float
    ic_train: float
    ic_val: float
    trained_date: str


@dataclass(frozen=True)
class ModelInsights:
    """Full v9 payload insights, grouped for UI consumption."""

    version: str
    trained_date: str
    universe_size: int
    horizons: dict[int, HorizonInsights]
    ensemble_weights: dict[int, float]
    regime_weights: dict[str, dict[int, float]]


def load_model_insights(path: Optional[Path] = None) -> Optional[ModelInsights]:
    """Load v9 model metadata from pickle. Returns None on failure."""
    model_path = path or MODEL_PATH
    if not model_path.exists():
        logger.warning(f"Model file not found: {model_path}")
        return None
    try:
        with open(model_path, "rb") as f:
            payload = _NumpyCompatUnpickler(f).load()
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return None

    if not isinstance(payload, dict) or "horizons" not in payload:
        logger.error("Model payload is not a v9-style dict")
        return None

    horizons: dict[int, HorizonInsights] = {}
    for h, h_payload in payload["horizons"].items():
        try:
            horizons[int(h)] = HorizonInsights(
                horizon=int(h),
                feature_names=list(h_payload.get("feature_names", [])),
                feature_importance=dict(h_payload.get("feature_importance", {})),
                shap_importance=dict(h_payload.get("shap_importance", {})),
                cv_ic=float(h_payload.get("cv_ic", 0.0)),
                cv_ic_std=float(h_payload.get("cv_ic_std", 0.0)),
                cv_ic_sharpe=float(h_payload.get("cv_ic_sharpe", 0.0)),
                ic_train=float(h_payload.get("ic_train", 0.0)),
                ic_val=float(h_payload.get("ic_val", 0.0)),
                trained_date=str(h_payload.get("trained_date", "")),
            )
        except Exception as e:
            logger.warning(f"Skipping horizon {h}: {e}")

    return ModelInsights(
        version=str(payload.get("version", "unknown")),
        trained_date=str(payload.get("trained_date", "")),
        universe_size=int(payload.get("universe_size", 0)),
        horizons=horizons,
        ensemble_weights={int(k): float(v) for k, v in payload.get("ensemble_weights", {}).items()},
        regime_weights={
            str(regime): {int(h): float(w) for h, w in weights.items()}
            for regime, weights in payload.get("regime_weights", {}).items()
        },
    )


# ── Walk-forward backtest loader ──────────────────────────────────────────────

def find_latest_walkforward_csv(directory: Optional[Path] = None) -> Optional[Path]:
    """Return path to the most recent `wf_ml_*.csv` in out/backtest/."""
    bt_dir = directory or BACKTEST_DIR
    if not bt_dir.exists():
        return None
    candidates = sorted(bt_dir.glob("wf_ml_*.csv"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def load_walkforward_df(path: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Load walk-forward CSV. Returns None if unavailable or malformed."""
    csv_path = path or find_latest_walkforward_csv()
    if csv_path is None or not csv_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path)
        if "pred_date" in df.columns:
            df["pred_date"] = pd.to_datetime(df["pred_date"])
        return df
    except Exception as e:
        logger.warning(f"Failed to read {csv_path}: {e}")
        return None


# ── Chart helpers ─────────────────────────────────────────────────────────────

def _layout(**kwargs):
    """Base Plotly layout matching dashboard.py theme."""
    if not _DASH_AVAILABLE:
        return None
    defaults = dict(
        paper_bgcolor=BG,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, family="JetBrains Mono, monospace", size=12),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER),
        margin=dict(l=60, r=20, t=48, b=40),
    )
    defaults.update(kwargs)
    return go.Layout(**defaults)


def create_shap_chart(insights: HorizonInsights, top_n: int = 20) -> "go.Figure":
    """Horizontal bar chart of Top-N SHAP feature importances for a horizon."""
    shap = insights.shap_importance
    if not shap:
        return go.Figure(layout=_layout(title=f"No SHAP data for horizon {insights.horizon}d"))

    # Sort ascending so top features appear at top of horizontal bar chart
    items = sorted(shap.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    items.reverse()
    features = [k for k, _ in items]
    values = [v for _, v in items]
    colors = [BLUE if v >= 0 else RED for v in values]

    fig = go.Figure(
        data=go.Bar(
            x=values, y=features, orientation="h",
            marker=dict(color=colors), hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        ),
        layout=_layout(
            title=f"SHAP Feature Importance — {insights.horizon}d horizon (Top {len(items)})",
            xaxis=dict(title="SHAP importance", gridcolor=GRID),
            yaxis=dict(title="", gridcolor=GRID, automargin=True),
            height=max(400, 20 * len(items)),
        ),
    )
    return fig


def create_feature_importance_chart(insights: HorizonInsights, top_n: int = 20) -> "go.Figure":
    """Horizontal bar chart of LightGBM split-count feature importance."""
    fi = insights.feature_importance
    if not fi:
        return go.Figure(layout=_layout(title=f"No feature importance for horizon {insights.horizon}d"))

    items = sorted(fi.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    items.reverse()
    features = [k for k, _ in items]
    values = [v for _, v in items]

    fig = go.Figure(
        data=go.Bar(
            x=values, y=features, orientation="h",
            marker=dict(color=GOLD), hovertemplate="%{y}: %{x:.0f}<extra></extra>",
        ),
        layout=_layout(
            title=f"LightGBM Feature Importance — {insights.horizon}d (Top {len(items)})",
            xaxis=dict(title="Split count", gridcolor=GRID),
            yaxis=dict(title="", gridcolor=GRID, automargin=True),
            height=max(400, 20 * len(items)),
        ),
    )
    return fig


def create_cv_ic_chart(insights: ModelInsights) -> "go.Figure":
    """Grouped bar chart of CV IC / IC-Sharpe per horizon."""
    horizons_sorted = sorted(insights.horizons.keys())
    labels = [f"{h}d" for h in horizons_sorted]
    cv_ic = [insights.horizons[h].cv_ic for h in horizons_sorted]
    cv_ic_sharpe = [insights.horizons[h].cv_ic_sharpe for h in horizons_sorted]
    val_ic = [insights.horizons[h].ic_val for h in horizons_sorted]

    fig = go.Figure(layout=_layout(
        title="Cross-Validation IC Performance (higher = better)",
        xaxis=dict(title="Horizon", gridcolor=GRID),
        yaxis=dict(title="IC", gridcolor=GRID),
        barmode="group",
        height=380,
    ))
    fig.add_trace(go.Bar(name="CV IC", x=labels, y=cv_ic, marker_color=BLUE,
                         hovertemplate="%{x} CV_IC: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Bar(name="Val IC", x=labels, y=val_ic, marker_color=GREEN,
                         hovertemplate="%{x} Val_IC: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Bar(name="CV IC-Sharpe", x=labels, y=cv_ic_sharpe, marker_color=GOLD,
                         hovertemplate="%{x} IC-Sharpe: %{y:.2f}<extra></extra>"))
    return fig


def create_regime_weights_chart(insights: ModelInsights) -> "go.Figure":
    """Stacked bar chart showing horizon weight distribution per regime."""
    if not insights.regime_weights:
        return go.Figure(layout=_layout(title="No regime weights in payload"))

    regimes = list(insights.regime_weights.keys())
    horizons_sorted = sorted({h for weights in insights.regime_weights.values() for h in weights.keys()})
    # Regime-friendly color mapping; fallback to theme palette for unknown regimes
    regime_colors = {"crisis": RED, "elevated": GOLD, "normal": BLUE, "low_vol": GREEN}

    fig = go.Figure(layout=_layout(
        title="Regime-Adaptive Horizon Weights",
        xaxis=dict(title="Regime", gridcolor=GRID),
        yaxis=dict(title="Weight", gridcolor=GRID, tickformat=".0%"),
        barmode="stack",
        height=360,
    ))
    for h in horizons_sorted:
        fig.add_trace(go.Bar(
            name=f"{h}d",
            x=regimes,
            y=[insights.regime_weights[r].get(h, 0.0) for r in regimes],
            hovertemplate="%{x} " + f"{h}d: " + "%{y:.0%}<extra></extra>",
        ))
    return fig


def create_equity_curve_from_wf(df: pd.DataFrame) -> "go.Figure":
    """Cumulative long, short, and long/short equity curves from walk-forward."""
    if df is None or df.empty or "ls_ret" not in df.columns:
        return go.Figure(layout=_layout(title="No walk-forward data"))

    df = df.sort_values("pred_date") if "pred_date" in df.columns else df.copy()
    dates = df["pred_date"] if "pred_date" in df.columns else df.index
    cum_long = (1 + df.get("long_ret", pd.Series([0.0] * len(df)))).cumprod()
    cum_short = (1 + df.get("short_ret", pd.Series([0.0] * len(df)))).cumprod()
    cum_ls = (1 + df["ls_ret"]).cumprod()

    fig = go.Figure(layout=_layout(
        title="Walk-Forward Equity Curves (cumulative return)",
        xaxis=dict(title="Date", gridcolor=GRID),
        yaxis=dict(title="Cumulative Return (1.0 = start)", gridcolor=GRID),
        height=420,
    ))
    fig.add_trace(go.Scatter(x=dates, y=cum_long, name="Long", line=dict(color=GREEN, width=2)))
    fig.add_trace(go.Scatter(x=dates, y=cum_short, name="Short (inverted)",
                             line=dict(color=RED, width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=dates, y=cum_ls, name="Long/Short Spread",
                             line=dict(color=GOLD, width=3)))
    return fig


def create_quintile_chart(df: pd.DataFrame) -> "go.Figure":
    """Mean quintile returns + L/S spread; monotonicity indicates model signal quality."""
    q_cols = ["q1_ret", "q2_ret", "q3_ret", "q4_ret", "q5_ret"]
    if df is None or df.empty or not all(c in df.columns for c in q_cols):
        return go.Figure(layout=_layout(title="No quintile data in walk-forward CSV"))

    means = [df[c].dropna().mean() * 100 for c in q_cols]
    labels = ["Q1 (worst)", "Q2", "Q3", "Q4", "Q5 (best)"]
    colors = [RED, "#b06a2b", GOLD, "#5ba3d9", GREEN]

    monotonic = all(means[i] <= means[i + 1] for i in range(4))
    spread = means[-1] - means[0]

    fig = go.Figure(layout=_layout(
        title=(
            f"Cross-Sectional Quintile Returns per Period "
            f"(L/S Spread {spread:+.2f}%, Monotonic: {'YES' if monotonic else 'NO'})"
        ),
        xaxis=dict(title="Quintile (by model score)", gridcolor=GRID),
        yaxis=dict(title="Mean return per period (%)", gridcolor=GRID),
        height=380,
    ))
    fig.add_trace(go.Bar(
        x=labels, y=means, marker_color=colors,
        hovertemplate="%{x}: %{y:+.2f}%<extra></extra>",
    ))
    return fig


def create_regime_breakdown_chart(df: pd.DataFrame) -> "go.Figure":
    """L/S return grouped by market regime (crisis / elevated / normal / low_vol)."""
    if df is None or df.empty or "regime" not in df.columns or "ls_ret" not in df.columns:
        return go.Figure(layout=_layout(title="No regime breakdown available"))

    grouped = df.groupby("regime")["ls_ret"].agg(["mean", "count"]).reset_index()
    if grouped.empty:
        return go.Figure(layout=_layout(title="No regime breakdown available"))

    regime_colors = {"crisis": RED, "elevated": GOLD, "normal": BLUE, "low_vol": GREEN}
    colors = [regime_colors.get(str(r), BLUE) for r in grouped["regime"]]

    fig = go.Figure(layout=_layout(
        title="L/S Return by Market Regime (mean per period)",
        xaxis=dict(title="Regime", gridcolor=GRID),
        yaxis=dict(title="Mean L/S return (%)", gridcolor=GRID),
        height=360,
    ))
    fig.add_trace(go.Bar(
        x=grouped["regime"],
        y=grouped["mean"] * 100,
        marker_color=colors,
        text=[f"n={int(n)}" for n in grouped["count"]],
        textposition="outside",
        hovertemplate="%{x}: %{y:+.3f}% (n=%{text})<extra></extra>",
    ))
    return fig


# ── Cross-sectional rank table helpers ────────────────────────────────────────

def rank_rows_for_table(ranks: dict[str, float], top_n: int = 10) -> list[dict]:
    """Return list of {rank, symbol, score, bucket} dicts for rendering in a
    DataTable. 'bucket' is 'TOP' or 'BOTTOM' — used for conditional styling."""
    if not ranks:
        return []
    sorted_items = sorted(ranks.items(), key=lambda kv: kv[1], reverse=True)
    rows: list[dict] = []
    top = sorted_items[:top_n]
    bottom = sorted_items[-top_n:]
    for i, (sym, score) in enumerate(top, 1):
        rows.append({"rank": i, "symbol": sym, "score": round(score, 2), "bucket": "TOP"})
    for i, (sym, score) in enumerate(bottom, 1):
        rows.append({
            "rank": len(sorted_items) - top_n + i,
            "symbol": sym, "score": round(score, 2), "bucket": "BOTTOM",
        })
    return rows


# ── Tab builder ──────────────────────────────────────────────────────────────

def build_ml_insights_tab(watchlist: list[str]) -> "html.Div":
    """Construct the full ML Insights tab. Model metadata is loaded eagerly;
    cross-sectional ranks defer to a button click (yfinance is slow).
    """
    if not _DASH_AVAILABLE:
        return html.Div("Dash not available")

    insights = load_model_insights()

    # ── Model Insights section ──
    if insights is None:
        model_section = dbc.Alert(
            [
                html.Strong("⚠ 模型未加载 "),
                html.Span(
                    f"未找到 {MODEL_PATH.name} 或反序列化失败。"
                    "请先运行 scripts/train_ml_model.py 训练模型。",
                ),
            ],
            color="warning",
        )
    else:
        horizons_sorted = sorted(insights.horizons.keys())
        model_meta_card = dbc.Card(dbc.CardBody([
            html.H6(
                f"v{insights.version} · trained {insights.trained_date} · universe {insights.universe_size}",
                style={"color": GOLD, "marginBottom": "4px"},
            ),
            html.P(
                f"Horizons: {horizons_sorted} · Ensemble weights: " +
                ", ".join(f"{h}d={insights.ensemble_weights.get(h, 0.0):.0%}" for h in horizons_sorted),
                style={"color": TEXT, "fontSize": "12px", "marginBottom": 0},
            ),
        ]), style={"backgroundColor": CARD, "border": f"1px solid {BORDER}", "marginBottom": "12px"})

        horizon_dropdown = dcc.Dropdown(
            id="ml-horizon-selector",
            options=[{"label": f"{h}d horizon", "value": h} for h in horizons_sorted],
            value=horizons_sorted[1] if len(horizons_sorted) > 1 else horizons_sorted[0],
            clearable=False,
            style={"backgroundColor": CARD, "border": f"1px solid {BORDER}", "color": TEXT},
        )

        model_section = html.Div([
            html.H4("A. 模型洞察 (v9 Payload)", style={"color": GOLD, "marginBottom": "12px"}),
            model_meta_card,
            dbc.Row([
                dbc.Col([html.Label("Horizon:", style={"color": TEXT, "fontSize": "12px"}), horizon_dropdown], width=3),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col(dcc.Graph(id="ml-shap-chart", config={"displayModeBar": False}), width=6),
                dbc.Col(dcc.Graph(id="ml-fi-chart", config={"displayModeBar": False}), width=6),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col(dcc.Graph(figure=create_cv_ic_chart(insights),
                                  config={"displayModeBar": False}), width=6),
                dbc.Col(dcc.Graph(figure=create_regime_weights_chart(insights),
                                  config={"displayModeBar": False}), width=6),
            ], className="mb-4"),
        ])

    # ── Cross-Sectional Ranks section (lazy, button-driven) ──
    cs_section = html.Div([
        html.H4("B. 当日横截面排名", style={"color": GOLD, "marginBottom": "12px"}),
        dbc.Alert(
            "点击下方按钮从 Yahoo Finance 抓取 watchlist 的 OHLCV 数据，"
            "实时计算横截面因子排名。首次抓取约 10-20 秒。",
            color="info", dismissable=True, style={"fontSize": "12px"},
        ),
        dbc.Button(
            "🔄 抓取并计算排名",
            id="ml-cs-refresh-btn",
            color="primary",
            size="sm",
            className="mb-3",
        ),
        dcc.Loading(
            id="ml-cs-loading",
            type="circle",
            children=html.Div(id="ml-cs-table-container"),
        ),
        dcc.Store(id="ml-cs-watchlist-store", data=watchlist),
    ], className="mt-4")

    # ── Walk-Forward Backtest section ──
    wf_df = load_walkforward_df()
    if wf_df is None or wf_df.empty:
        wf_section = html.Div([
            html.H4("C. 走行式回测", style={"color": GOLD, "marginBottom": "12px"}),
            dbc.Alert([
                html.Strong("⚠ 未发现 ML 走行式回测结果 "),
                html.Br(),
                html.Span(
                    f"请运行以下命令生成回测数据，文件会输出到 {BACKTEST_DIR.relative_to(Path(__file__).parent)}/wf_ml_*.csv：",
                    style={"fontSize": "12px"},
                ),
                html.Pre(
                    "python main.py --backtest --backtest-mode ml",
                    style={"color": GOLD, "backgroundColor": "#0d1117",
                           "padding": "8px", "marginTop": "8px", "fontSize": "12px"},
                ),
            ], color="warning"),
        ], className="mt-4")
    else:
        # Compute headline metrics for a summary card
        ls_rets = wf_df["ls_ret"].dropna() if "ls_ret" in wf_df.columns else pd.Series(dtype=float)
        mean_ls = float(ls_rets.mean()) if len(ls_rets) else 0.0
        std_ls = float(ls_rets.std()) if len(ls_rets) > 1 else 0.0
        n_periods = len(ls_rets)
        # Approximate period→annual based on step; walk-forward default is 3mo step → 4 periods/yr
        periods_per_year = 4
        ann_sharpe = (mean_ls / std_ls) * np.sqrt(periods_per_year) if std_ls > 0 else 0.0
        ann_return = mean_ls * periods_per_year * 100

        wf_summary = dbc.Card(dbc.CardBody([
            html.H6(f"n={n_periods} periods · Ann. Return {ann_return:+.1f}% · Ann. Sharpe {ann_sharpe:+.2f}",
                    style={"color": GOLD, "marginBottom": 0}),
        ]), style={"backgroundColor": CARD, "border": f"1px solid {BORDER}", "marginBottom": "12px"})

        wf_section = html.Div([
            html.H4("C. 走行式回测", style={"color": GOLD, "marginBottom": "12px"}),
            wf_summary,
            dbc.Row([
                dbc.Col(dcc.Graph(figure=create_equity_curve_from_wf(wf_df),
                                  config={"displayModeBar": False}), width=12),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col(dcc.Graph(figure=create_quintile_chart(wf_df),
                                  config={"displayModeBar": False}), width=6),
                dbc.Col(dcc.Graph(figure=create_regime_breakdown_chart(wf_df),
                                  config={"displayModeBar": False}), width=6),
            ]),
        ], className="mt-4")

    return html.Div([model_section, cs_section, wf_section], className="px-1")


# ── Callbacks ─────────────────────────────────────────────────────────────────

def register_ml_insights_callbacks(app: "dash.Dash") -> None:
    """Wire up callbacks that depend on the ML Insights tab being rendered.

    Must be called after the tab has been built at least once so the IDs exist.
    """
    if not _DASH_AVAILABLE:
        return

    insights = load_model_insights()

    @app.callback(
        Output("ml-shap-chart", "figure"),
        Output("ml-fi-chart", "figure"),
        Input("ml-horizon-selector", "value"),
    )
    def update_horizon_charts(horizon):
        if insights is None or horizon is None or horizon not in insights.horizons:
            empty = go.Figure(layout=_layout(title="No horizon data"))
            return empty, empty
        h_insights = insights.horizons[int(horizon)]
        return create_shap_chart(h_insights), create_feature_importance_chart(h_insights)

    @app.callback(
        Output("ml-cs-table-container", "children"),
        Input("ml-cs-refresh-btn", "n_clicks"),
        State("ml-cs-watchlist-store", "data"),
        prevent_initial_call=True,
    )
    def refresh_cross_sectional(n_clicks, watchlist):
        if not n_clicks or not watchlist:
            return html.P("点击按钮以抓取数据。", style={"color": TEXT, "fontSize": "12px"})
        try:
            from src.data.quant_score import compute_cross_sectional_ranks
            ranks = compute_cross_sectional_ranks(list(watchlist))
        except Exception as e:
            logger.error(f"Cross-sectional compute failed: {e}")
            return dbc.Alert(f"抓取失败: {e}", color="danger")

        if not ranks:
            return dbc.Alert("未返回任何排名数据 — 检查 watchlist 和网络。", color="warning")

        rows = rank_rows_for_table(ranks, top_n=10)
        return dash_table.DataTable(
            data=rows,
            columns=[
                {"name": "Rank", "id": "rank"},
                {"name": "Symbol", "id": "symbol"},
                {"name": "Score (0-100)", "id": "score", "type": "numeric",
                 "format": {"specifier": ".2f"}},
                {"name": "Bucket", "id": "bucket"},
            ],
            style_header={
                "backgroundColor": BG, "color": GOLD, "fontWeight": "bold",
                "border": f"1px solid {BORDER}",
            },
            style_cell={
                "backgroundColor": CARD, "color": TEXT,
                "fontFamily": "JetBrains Mono, monospace", "fontSize": "12px",
                "border": f"1px solid {BORDER}", "padding": "6px",
            },
            style_data_conditional=[
                {"if": {"filter_query": "{bucket} = 'TOP'"},
                 "backgroundColor": "#0b2e17", "color": GREEN},
                {"if": {"filter_query": "{bucket} = 'BOTTOM'"},
                 "backgroundColor": "#2e0b0b", "color": RED},
            ],
        )
