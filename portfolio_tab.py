"""Portfolio Management Tab — Plotly/Dash module.

Provides live portfolio tracking with quant scoring, allocation analysis,
P&L visualization, and rebalancing recommendations.
"""
from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd

# ── Theme (inline to avoid circular imports with dashboard.py) ────────────────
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

# ── Signal colours ────────────────────────────────────────────────────────────
SIGNAL_COLORS: dict[str, str] = {
    "STRONG_BUY": GREEN,
    "BUY": BLUE,
    "HOLD": GOLD,
    "SELL": RED,
    "STRONG_SELL": "#8b0000",
    "AVOID": "#8b0000",
}

# ── Chinese translations ─────────────────────────────────────────────────────
SIGNAL_CN: dict[str, str] = {
    "STRONG_BUY": "强烈买入",
    "BUY": "买入",
    "HOLD": "持有",
    "SELL": "卖出",
    "STRONG_SELL": "强烈卖出",
    "AVOID": "回避",
}
ACTION_CN: dict[str, str] = {
    "◆ OPEN": "◆ 建仓",
    "▲ ADD": "▲ 加仓",
    "— HOLD": "持有无忧",
    "▼ TRIM": "▼ 减仓",
    "✕ EXIT": "✕ 清仓",
    "✕ AVOID": "✕ 回避",
    "👀 WATCH": "👀 观察",
}
REGIME_CN: dict[str, str] = {
    "breakout": "突破",
    "continuation": "延续",
    "neutral": "中性",
    "exhaustion": "衰竭",
    "deterioration": "恶化",
}

# ── Default watchlist ─────────────────────────────────────────────────────────
WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
    "META", "TSLA", "AVGO", "NOW", "V",
    "LLY", "COST", "CRWD",
]

# ── User actual holdings (pre-populated from HSBC screenshots 2026-04-10) ─────
# Format: symbol → (shares, avg_cost_usd)
USER_HOLDINGS: dict[str, tuple[float, float]] = {
    "VOO":   (28,  615.797),   # Vanguard S&P 500 ETF
    "QQQ":   (28,  600.883),   # Invesco QQQ (Nasdaq-100 ETF)
    "GOOGL": (25,  318.930),   # Alphabet Inc Cl A
    "NVDA":  (40,  183.660),   # NVIDIA Corp
    "KWEB":  (200, 28.800),    # KraneShares CSI China Internet ETF
}
# Available buying power (cash in account)
CASH_BALANCE_USD: float = 23_260.57

# ── ETF classification ───────────────────────────────────────────────────────
# Core broad-market ETFs: portfolio anchors, DCA targets, high exit threshold
CORE_ETFS: set[str] = {"VOO", "QQQ", "SPY", "VTI", "IVV"}
# Thematic/sector ETFs: treated like concentrated bets, normal exit rules
THEMATIC_ETFS: set[str] = {"KWEB", "IWM", "DIA", "XLK", "XLF", "ARKK", "SOXX",
                           "SMH", "XLE", "GDX", "EEM", "VWO", "TLT", "HYG"}
# Combined for detection
ALL_KNOWN_ETFS: set[str] = CORE_ETFS | THEMATIC_ETFS


def _is_etf(symbol: str, yf_info: dict | None = None) -> bool:
    """Detect whether a symbol is an ETF.

    Uses a known-symbols set first (fast path), then falls back to yfinance
    quoteType for unknown symbols.
    """
    sym = symbol.upper()
    if sym in ALL_KNOWN_ETFS:
        return True
    if yf_info and yf_info.get("quoteType", "").upper() == "ETF":
        return True
    return False


# ── Signal thresholds ─────────────────────────────────────────────────────────
def _score_to_signal(score: float, is_etf: bool = False) -> str:
    """Convert composite score to signal.

    ETFs use the same thresholds as stocks.  Now that ETF scoring uses a
    technical-dominant blend (90/10), their scores are no longer artificially
    depressed — a 65 means the same thing for both ETFs and stocks.
    """
    if score >= 68:
        return "STRONG_BUY"
    if score >= 55:
        return "BUY"
    if score >= 45:
        return "HOLD"
    if score >= 35:
        return "SELL"
    return "STRONG_SELL"


# ── Risk tier (display layer — replaces 5-tier signal for end users) ─────────
RISK_TIER_CN: dict[str, str] = {
    "safe":  "🟢 安全持有",
    "watch": "🟡 注意观察",
    "alert": "🔴 风险警示",
}

RISK_ACTION_CN: dict[str, str] = {
    "hold_safe": "持有无忧",
    "monitor":   "密切关注",
    "reduce":    "考虑减仓",
    "avoid":     "建议回避",
}

CONFIDENCE_CN: dict[str, str] = {
    "high":   "🟢 高置信",
    "medium": "🟡 中置信",
    "low":    "🔴 低置信",
}


def _score_to_risk_tier(score: float) -> tuple[str, str]:
    """Convert 0-100 quant score to a 3-tier risk display label.

    Returns (tier_key, display_label).
    This is a DISPLAY-LAYER mapping — the underlying 5-tier signal logic
    is preserved internally for downstream compatibility.

    Thresholds approximate top-60% / middle-20% / bottom-20% of the score
    distribution observed in production scoring.
    """
    if score >= 55:
        return "safe", RISK_TIER_CN["safe"]
    if score >= 40:
        return "watch", RISK_TIER_CN["watch"]
    return "alert", RISK_TIER_CN["alert"]


def _compute_confidence_level(
    prediction_uncertainty: float = 0.0,
    signal_regime: str = "neutral",
) -> tuple[str, str]:
    """Compute signal confidence from ML prediction uncertainty + regime.

    Returns (confidence_key, display_label).
    Low confidence means the model is unreliable — signals should be
    treated with extra caution.

    Sources of low confidence:
    - High prediction_uncertainty: ensemble sub-models disagree
    - Exhaustion/deterioration regime: trend reversal likely
    """
    unstable_regimes = {"exhaustion", "deterioration"}

    if prediction_uncertainty >= 0.15 or signal_regime in unstable_regimes:
        return "low", CONFIDENCE_CN["low"]
    if prediction_uncertainty < 0.05 and signal_regime not in unstable_regimes:
        return "high", CONFIDENCE_CN["high"]
    return "medium", CONFIDENCE_CN["medium"]


def _portfolio_risk_level(avg_score: float, n_alerts: int, total: int) -> tuple[str, str]:
    """Compute portfolio-level risk assessment.

    Returns (level_key, display_label).
    """
    alert_ratio = n_alerts / max(total, 1)
    if avg_score >= 55 and alert_ratio <= 0.1:
        return "low", "🟢 低风险"
    if avg_score < 40 or alert_ratio > 0.3:
        return "high", "🔴 高风险"
    return "medium", "🟡 中等风险"


def _portfolio_health(n_warnings: int, avg_score: float) -> tuple[str, str]:
    """Compute portfolio health status.

    Returns (health_key, display_label).
    """
    if n_warnings == 0 and avg_score >= 50:
        return "healthy", "✅ 健康"
    if n_warnings >= 3 or avg_score < 35:
        return "warning", "⚠️ 警告"
    return "caution", "🔶 注意"


# ── Dash imports (optional guard already handled by dashboard.py) ─────────────
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
from dash.dash_table import DataTable

# ── Import helpers ────────────────────────────────────────────────────────────
from portfolio_import import build_import_section, register_import_callbacks


# ── Chart layout helper (mirrors dashboard.py) ───────────────────────────────
def _layout(**kwargs) -> go.Layout:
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


def _make_kpi_card(label: str, value: str, color: str = TEXT) -> dbc.Card:
    return dbc.Card(dbc.CardBody([
        html.P(
            label,
            style={
                "fontSize": "11px",
                "color": TEXT,
                "marginBottom": "4px",
                "textTransform": "uppercase",
                "letterSpacing": "0.05em",
            },
        ),
        html.H4(
            value,
            style={
                "color": color,
                "margin": 0,
                "fontWeight": 700,
                "fontFamily": "JetBrains Mono, monospace",
            },
        ),
    ]), style={"backgroundColor": CARD, "border": f"1px solid {BORDER}", "borderRadius": "8px"})


# ── Data fetching ─────────────────────────────────────────────────────────────

def fetch_portfolio_data(holdings: list[dict]) -> pd.DataFrame:
    """Fetch live prices and run the full analysis framework for each holding.

    Integrates (in order):
      1. yfinance price + OHLCV history
      2. TechnicalDataFetcher → 25+ technical indicators
      3. compute_quant_scores → 11-subscore composite
      4. LGBMPredictor.predict → Alpha158 ML score (blended into final)
      5. compute_signal_dynamics → score velocity, acceleration, regime
      6. PortfolioOptimizer.optimize → mean-variance target weights
      7. compute_position_size → Half-Kelly / vol-adjusted share counts

    Returns:
        DataFrame with columns: symbol, shares, avg_cost, current_price,
        market_value, pnl_dollar, pnl_pct, weight_pct, quant_score,
        ml_score, dynamics_score, signal_regime, tech_score, fund_score,
        signal, trend_gate, atr_pct, opt_weight_pct, rec_shares.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    _EMPTY_COLS = [
        "symbol", "shares", "avg_cost", "current_price", "market_value",
        "pnl_dollar", "pnl_pct", "weight_pct", "quant_score", "ml_score",
        "dynamics_score", "signal_regime", "tech_score", "fund_score",
        "signal", "trend_gate", "atr_pct", "opt_weight_pct", "rec_shares",
        "target_price", "change_pct", "risk_tier", "confidence_level",
        "prediction_uncertainty",
    ]
    try:
        import yfinance as yf
        from src.data.technical import TechnicalDataFetcher
        from src.data.quant_score import compute_quant_scores
        from src.data.models import PriceData, FundamentalData
        from src.ml.predictor import LGBMPredictor
        from src.data.signal_dynamics import compute_signal_dynamics
        from src.ml.portfolio import PortfolioOptimizer
        from src.risk.position_sizer import compute_position_size
        from src.data.options import OptionsDataFetcher
        from src.data.institutional import InstitutionalDataFetcher
        from src.data.analyst import AnalystIntelligenceFetcher
    except ImportError as exc:
        logger.warning("Framework import failed: %s", exc)
        return pd.DataFrame(columns=_EMPTY_COLS)

    tech_fetcher = TechnicalDataFetcher()
    options_fetcher = OptionsDataFetcher()
    institutional_fetcher = InstitutionalDataFetcher()
    analyst_fetcher = AnalystIntelligenceFetcher()
    predictor = LGBMPredictor()          # loads models/lgbm_alpha158.pkl
    optimizer = PortfolioOptimizer(
        max_positions=20,
        long_pct=1.0,       # long-only, use full equity allocation
        short_pct=0.0,
        max_stock_pct=0.20,
        max_sector_pct=0.40,
        long_threshold=55.0,
        short_threshold=35.0,
        tc_bps=5.0,
        core_etf_symbols=CORE_ETFS,
        core_etf_floor_pct=0.05,
        core_etf_crash_threshold=30.0,
    )

    rows: list[dict] = []
    price_histories: dict[str, pd.Series] = {}   # for portfolio optimizer

    for holding in holdings:
        symbol = str(holding.get("symbol", "")).strip().upper()
        if not symbol:
            continue

        try:
            shares = float(holding.get("shares") or 0)
        except (TypeError, ValueError):
            shares = 0.0
        try:
            avg_cost = float(holding.get("avg_cost") or 0)
        except (TypeError, ValueError):
            avg_cost = 0.0

        row: dict = {
            "symbol": symbol,
            "shares": shares,
            "avg_cost": avg_cost,
            "current_price": float("nan"),
            "market_value": float("nan"),
            "pnl_dollar": float("nan"),
            "pnl_pct": float("nan"),
            "weight_pct": float("nan"),
            "quant_score": float("nan"),
            "ml_score": float("nan"),
            "dynamics_score": float("nan"),
            "signal_regime": "neutral",
            "tech_score": float("nan"),
            "fund_score": float("nan"),
            "signal": "HOLD",
            "trend_gate": True,
            "atr_pct": float("nan"),
            "opt_weight_pct": float("nan"),
            "rec_shares": 0,
            "target_price": float("nan"),
        }

        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="2y")

            if hist.empty:
                rows.append(row)
                continue

            current_price = float(hist["Close"].iloc[-1])
            row["current_price"] = current_price
            price_histories[symbol] = hist["Close"]

            if shares > 0:
                row["market_value"] = current_price * shares
                if avg_cost > 0:
                    row["pnl_dollar"] = (current_price - avg_cost) * shares
                    row["pnl_pct"] = (current_price - avg_cost) / avg_cost * 100.0

            # ── 1. Build PriceData ────────────────────────────────────────
            prev_close = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else current_price
            change_pct = (current_price - prev_close) / prev_close * 100.0 if prev_close else 0.0
            price_data = PriceData(
                symbol=symbol,
                current_price=current_price,
                previous_close=prev_close,
                change_pct=change_pct,
                high_52w=float(hist["High"].tail(252).max()),
                low_52w=float(hist["Low"].tail(252).min()),
                volume=int(hist["Volume"].iloc[-1]),
                avg_volume=int(hist["Volume"].tail(20).mean()),
                history_csv=hist["Close"].tail(60).to_csv(),
            )

            # ── 2. Technical indicators ───────────────────────────────────
            tech_indicators = tech_fetcher.compute_indicators(symbol, hist)
            atr_raw = getattr(tech_indicators, "atr_14",
                              getattr(tech_indicators, "atr", None))
            atr_pct = float(atr_raw) / current_price if atr_raw and current_price > 0 else 0.018
            row["atr_pct"] = round(atr_pct, 5)

            # ── 3. Fundamental data ───────────────────────────────────────
            info: dict = {}
            try:
                info = ticker.info or {}
            except Exception:
                pass
            fund_data = FundamentalData(
                symbol=symbol,
                market_cap=info.get("marketCap"),
                trailing_pe=info.get("trailingPE"),
                forward_pe=info.get("forwardPE"),
                price_to_book=info.get("priceToBook"),
                dividend_yield=info.get("dividendYield"),
                beta=info.get("beta"),
                trailing_eps=info.get("trailingEps"),
                forward_eps=info.get("forwardEps"),
                revenue_growth=info.get("revenueGrowth"),
                earnings_growth=info.get("earningsGrowth"),
                profit_margins=info.get("profitMargins"),
                return_on_equity=info.get("returnOnEquity"),
                debt_to_equity=info.get("debtToEquity"),
                free_cashflow=info.get("freeCashflow"),
                sector=info.get("sector"),
                industry=info.get("industry"),
                analyst_target_mean=info.get("targetMeanPrice"),
                analyst_recommendation=info.get("recommendationKey"),
            )

            # ── Analyst target price ──────────────────────────────────────
            target_px = info.get("targetMeanPrice")
            if target_px is not None:
                try:
                    row["target_price"] = round(float(target_px), 2)
                except (TypeError, ValueError):
                    pass

            # ── 3b. Enrichment data (options, institutional, analyst) ────
            options_data = None
            institutional_data = None
            analyst_data = None
            etf_flag = _is_etf(symbol, info)
            if not etf_flag:
                try:
                    options_data = options_fetcher.fetch(symbol)
                except Exception:
                    pass
                try:
                    institutional_data = institutional_fetcher.fetch(symbol)
                except Exception:
                    pass
                try:
                    analyst_data = analyst_fetcher.fetch(symbol)
                except Exception:
                    pass

            # ── 4. Quant scoring (with full enrichment) ──────────────────
            scores = compute_quant_scores(
                price_data, tech_indicators, fund_data,
                options=options_data,
                institutional=institutional_data,
                analyst_intel=analyst_data,
                is_etf=etf_flag,
            )
            quant_base = scores.overall_score

            # ── 5. ML score (LightGBM Alpha158) ──────────────────────────
            ml_result = predictor.predict(symbol, hist)
            ml_score = ml_result.ml_score if ml_result.model_available else float("nan")
            row["ml_score"] = round(ml_score, 1) if not math.isnan(ml_score) else float("nan")

            # Blend: 70% quant + 30% ML if model available; pure quant otherwise
            if ml_result.model_available and not math.isnan(ml_score):
                final_score = 0.70 * quant_base + 0.30 * ml_score
            else:
                final_score = quant_base

            row["quant_score"] = round(final_score, 1)
            row["tech_score"] = round(scores.technical_composite, 1)
            row["fund_score"] = round(scores.fundamental_composite, 1)

            # Context-aware signal: "SELL" on unowned stocks → "AVOID"
            raw_signal = _score_to_signal(final_score)
            if shares <= 0 and raw_signal in ("SELL", "STRONG_SELL"):
                row["signal"] = "AVOID"
            else:
                row["signal"] = raw_signal
            row["trend_gate"] = scores.trend_gate_passes

            # ── Risk tier + confidence (display layer) ───────────────────
            _, risk_label = _score_to_risk_tier(final_score)
            row["risk_tier"] = risk_label
            row["prediction_uncertainty"] = ml_result.prediction_uncertainty if ml_result else 0.0
            row["change_pct"] = round(price_data.change_pct, 2)

            # ── 6. Signal dynamics (velocity + acceleration) ─────────────
            try:
                dynamics = compute_signal_dynamics(
                    symbol=symbol,
                    history_df=hist,
                    current_quant_score=final_score,
                    current_technicals=tech_indicators,
                )
                if dynamics:
                    row["dynamics_score"] = round(dynamics.dynamics_score, 1)
                    row["signal_regime"] = dynamics.regime_of_signal
            except Exception:
                pass  # dynamics is optional

            # ── Confidence level (needs signal_regime from dynamics) ──────
            _, conf_label = _compute_confidence_level(
                prediction_uncertainty=row.get("prediction_uncertainty", 0.0),
                signal_regime=row.get("signal_regime", "neutral"),
            )
            row["confidence_level"] = conf_label

        except Exception as exc:
            logger.debug("fetch_portfolio_data error for %s: %s", symbol, exc)

        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=_EMPTY_COLS)

    df = pd.DataFrame(rows)

    # ── Portfolio weight % (equity positions only) ────────────────────────────
    total_value = df.loc[df["shares"] > 0, "market_value"].sum()
    if total_value > 0:
        df["weight_pct"] = df.apply(
            lambda r: round(r["market_value"] / total_value * 100.0, 2)
            if r["shares"] > 0 and not math.isnan(r["market_value"])
            else 0.0,
            axis=1,
        )
    else:
        df["weight_pct"] = 0.0

    # ── 7. Portfolio optimizer (mean-variance with correlation penalty) ────────
    try:
        valid_scores = {
            row["symbol"]: row["quant_score"]
            for row in rows
            if not math.isnan(row.get("quant_score", float("nan")))
        }
        # weight_pct is computed on df after the loop — not available in rows dicts.
        # Use 0.0 for all (treat as a clean-slate optimization) to avoid NaN poisoning.
        current_weights = {row["symbol"]: 0.0 for row in rows}
        # Build price history matrix for correlation penalty
        price_hist_df: Optional[pd.DataFrame] = None
        if len(price_histories) >= 2:
            price_hist_df = pd.DataFrame(price_histories).dropna(how="all")

        opt_result = optimizer.optimize(
            ml_scores=valid_scores,
            current_weights=current_weights,
            price_history=price_hist_df,
            correlation_penalty=0.5,
            correlation_threshold=0.75,
        )
        opt_map = {p.symbol: round(p.target_weight * 100.0, 2) for p in opt_result.positions}
        df["opt_weight_pct"] = df["symbol"].map(opt_map).fillna(0.0)
    except Exception as exc:
        logger.warning("Portfolio optimizer failed: %s", exc)
        df["opt_weight_pct"] = float("nan")

    # ── 8. Position sizer (Half-Kelly / vol-adjusted / fixed-risk) ────────────
    total_nav = total_value + CASH_BALANCE_USD
    row_map = {r["symbol"]: r for r in rows}

    def _size_shares(row: pd.Series) -> int:
        sym = row["symbol"]
        price = float(row.get("current_price") or 0)
        if math.isnan(price) or price <= 0 or total_nav <= 0:
            return 0
        atr = float(row.get("atr_pct") or 0.018)
        if math.isnan(atr) or atr <= 0:
            atr = 0.018
        qs = float(row.get("quant_score") or 50)
        confidence = min(max(qs / 100.0, 0.0), 1.0)
        try:
            sizing = compute_position_size(
                portfolio_nav=total_nav,
                current_price=price,
                confidence=confidence,
                atr_pct=atr,
                max_position_pct=20.0,
            )
            return sizing.shares
        except Exception:
            return 0

    df["rec_shares"] = df.apply(_size_shares, axis=1)

    return df


# ── Recommendations ───────────────────────────────────────────────────────────

SIGNAL_BASE: dict[str, float] = {
    "STRONG_BUY": 1.0,
    "BUY": 0.75,
    "HOLD": 0.40,
    "SELL": 0.10,
    "STRONG_SELL": 0.0,
}


def compute_recommendations(
    df: pd.DataFrame,
    max_position_pct: float = 15.0,
) -> pd.DataFrame:
    """Add rebalancing recommendation columns to the portfolio DataFrame.

    Uses ``opt_weight_pct`` from the PortfolioOptimizer when available;
    falls back to a signal-weighted allocation otherwise.

    Adds columns: ``rec_weight_pct``, ``action``.
    (``rec_shares`` is already set by ``fetch_portfolio_data`` via position-sizer.)
    """
    df = df.copy()

    # ── Preferred: use optimizer target weights ───────────────────────────────
    has_opt = (
        "opt_weight_pct" in df.columns
        and df["opt_weight_pct"].notna().any()
        and (df["opt_weight_pct"] > 0).any()
    )

    if has_opt:
        df["rec_weight_pct"] = df["opt_weight_pct"].fillna(0.0).round(2)
    else:
        # Fallback: signal-weighted allocation
        raw_scores: list[float] = []
        for _, row in df.iterrows():
            signal = str(row.get("signal", "HOLD"))
            base = SIGNAL_BASE.get(signal, 0.40)
            quant = float(row.get("quant_score") or 50.0)
            if math.isnan(quant):
                quant = 50.0
            raw_scores.append(base * math.sqrt(quant / 100.0))

        total_raw = sum(raw_scores) or 1.0
        normalized = [r / total_raw * 100.0 for r in raw_scores]
        capped = [min(n, max_position_pct) for n in normalized]
        total_capped = sum(capped) or 1.0
        final_weights = [c / total_capped * 100.0 for c in capped]
        df["rec_weight_pct"] = [round(w, 2) for w in final_weights]

    # ── Action label (harmonized with signal + asset-type aware) ─────────────

    def _action(row: pd.Series) -> str:
        """Produce a rebalancing action consistent with the signal.

        Three asset-type strategies:
          • Core ETFs (VOO/QQQ/SPY): Portfolio anchors — DCA bias, only trim
            on extreme overweight, never exit unless crash (score < 30).
          • Thematic ETFs (KWEB, etc.): Treated like concentrated bets —
            normal exit rules, but no enrichment penalty.
          • Individual stocks: Full signal-based + optimizer weight logic.

        Includes specific share deltas (e.g. "▼ 减15股").
        """
        rec = float(row["rec_weight_pct"])
        weight = float(row.get("weight_pct") or 0.0)
        if math.isnan(weight):
            weight = 0.0
        shares = float(row.get("shares") or 0.0)
        rec_shares = float(row.get("rec_shares") or 0.0)
        if math.isnan(rec_shares):
            rec_shares = 0.0
        symbol = str(row.get("symbol", ""))
        signal = str(row.get("signal", "HOLD"))
        qs = float(row.get("quant_score") or 50.0)
        if math.isnan(qs):
            qs = 50.0

        is_core = symbol in CORE_ETFS
        is_thematic = symbol in THEMATIC_ETFS
        delta = int(rec_shares - shares)  # positive = buy, negative = sell

        def _trim_label() -> str:
            if delta < 0:
                return f"▼ 减{abs(delta)}股"
            return "▼ 减仓"

        def _add_label() -> str:
            if delta > 0:
                return f"▲ 加{delta}股"
            return "▲ 加仓"

        def _open_label() -> str:
            if rec_shares > 0:
                return f"◆ 建仓{int(rec_shares)}股"
            return "◆ 建仓"

        def _exit_label() -> str:
            return f"✕ 清仓{int(shares)}股" if shares > 0 else "✕ 清仓"

        # ── Watchlist (shares == 0) — action follows signal ───────────────
        if shares == 0.0:
            if signal in ("STRONG_BUY", "BUY"):
                return _open_label()
            if signal in ("SELL", "STRONG_SELL", "AVOID"):
                return "建议回避"
            return "密切关注"

        # ══════════════════════════════════════════════════════════════════
        # CORE ETFs — portfolio anchor strategy (DCA, high exit threshold)
        # ══════════════════════════════════════════════════════════════════
        if is_core:
            # Only exit in crash territory (score < 30)
            if qs < 30.0:
                return _exit_label()
            # Bearish but above crash → trim, never full exit
            if signal in ("SELL", "STRONG_SELL"):
                return _trim_label()
            # Bullish or neutral — DCA bias: add if underweight, hold otherwise
            if signal in ("STRONG_BUY", "BUY"):
                if rec > weight + 3:
                    return _add_label()
                return f"📌 持有(定投)"   # DCA hold for core ETFs
            # HOLD signal — hold steady
            return f"📌 持有(定投)"

        # ══════════════════════════════════════════════════════════════════
        # THEMATIC ETFs — concentrated bet strategy (normal exit rules)
        # ══════════════════════════════════════════════════════════════════
        if is_thematic:
            if signal in ("SELL", "STRONG_SELL"):
                if signal == "STRONG_SELL":
                    return _exit_label()
                return _trim_label()
            if signal in ("STRONG_BUY", "BUY"):
                if rec > weight + 3:
                    return _add_label()
                return "持有无忧"
            # HOLD — watch for rotation signal
            if rec < 0.5 and weight > 0:
                return _exit_label()
            if rec < weight - 3:
                return _trim_label()
            return "持有无忧"

        # ══════════════════════════════════════════════════════════════════
        # INDIVIDUAL STOCKS — full signal + optimizer weight logic
        # ══════════════════════════════════════════════════════════════════
        # Bearish → reduce or exit
        if signal in ("SELL", "STRONG_SELL"):
            if signal == "STRONG_SELL":
                return _exit_label()
            return _trim_label()

        # Bullish → never trim unless extremely overweight
        if signal in ("STRONG_BUY", "BUY"):
            if rec > 0 and weight > rec * 2.5 and weight > 25:
                return _trim_label()
            if rec > weight + 3:
                return _add_label()
            return "持有无忧"

        # Neutral (HOLD) — use weight comparison as tiebreaker
        if rec < 0.5 and weight > 0:
            return _exit_label()
        if rec > weight + 3:
            return _add_label()
        if rec < weight - 3:
            return _trim_label()
        return "持有无忧"

    df["action"] = df.apply(_action, axis=1)

    # ── rec_shares fallback (overwritten by position-sizer when available) ────
    if "rec_shares" not in df.columns or df["rec_shares"].isna().all():
        total_value = df.loc[df["shares"] > 0, "market_value"].sum()
        if math.isnan(total_value):
            total_value = 0.0

        def _rec_shares_fallback(row: pd.Series) -> float:
            price = float(row.get("current_price") or 0.0)
            if math.isnan(price) or price <= 0:
                return 0.0
            rec_value = total_value * row["rec_weight_pct"] / 100.0
            return round(rec_value / price, 4)

        df["rec_shares"] = df.apply(_rec_shares_fallback, axis=1)

    return df


# ── Charts ────────────────────────────────────────────────────────────────────

def create_allocation_chart(df: pd.DataFrame) -> go.Figure:
    """Two side-by-side pie charts: current vs recommended allocation."""
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "domain"}, {"type": "domain"}]],
        subplot_titles=["当前配置", "建议配置"],
    )

    # Left: current allocation (positions with shares > 0)
    current = df[df["shares"] > 0].copy()
    if not current.empty and current["market_value"].notna().any():
        current = current[current["market_value"].notna()]
        current_colors = [SIGNAL_COLORS.get(str(s), GOLD) for s in current["signal"]]
        fig.add_trace(go.Pie(
            labels=current["symbol"].tolist(),
            values=current["market_value"].tolist(),
            name="Current",
            marker=dict(colors=current_colors, line=dict(color=BG, width=2)),
            textfont=dict(family="JetBrains Mono, monospace", size=11),
            hovertemplate="<b>%{label}</b><br>Value: $%{value:,.0f}<br>Weight: %{percent}<extra></extra>",
        ), row=1, col=1)
    else:
        fig.add_trace(go.Pie(
            labels=["No positions"],
            values=[1],
            marker=dict(colors=[GRID]),
            showlegend=False,
        ), row=1, col=1)

    # Right: recommended allocation — prefer optimizer weights, fallback to signal-weighted
    has_opt = (
        "opt_weight_pct" in df.columns
        and df["opt_weight_pct"].notna().any()
        and (df["opt_weight_pct"] > 0).any()
    )
    rec_col = "opt_weight_pct" if has_opt else "rec_weight_pct"
    rec_label = "Optimizer (MV)" if has_opt else "Signal-Weighted"
    rec_colors = [SIGNAL_COLORS.get(str(s), GOLD) for s in df["signal"]]
    fig.add_trace(go.Pie(
        labels=df["symbol"].tolist(),
        values=df[rec_col].tolist(),
        name=rec_label,
        marker=dict(colors=rec_colors, line=dict(color=BG, width=2)),
        textfont=dict(family="JetBrains Mono, monospace", size=11),
        hovertemplate=f"<b>%{{label}}</b><br>{rec_label}: %{{percent}}<extra></extra>",
    ), row=1, col=2)

    fig.update_layout(_layout(
        title=f"当前 vs 建议配置 ({rec_label})",
        height=420,
        legend=dict(
            orientation="h",
            y=-0.12,
            x=0.5,
            xanchor="center",
            font=dict(size=10),
        ),
        showlegend=True,
    ))
    return fig


def create_pnl_chart(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of unrealized P&L % by position."""
    plot_df = df[
        (df["shares"] > 0) &
        (df["avg_cost"] > 0) &
        df["pnl_pct"].notna()
    ].copy()

    fig = go.Figure()

    if plot_df.empty:
        fig.add_annotation(
            x=0.5, y=0.5, xref="paper", yref="paper",
            text="暂无持仓成本数据",
            showarrow=False, font=dict(color=TEXT, size=14),
        )
        fig.update_layout(_layout(title="各持仓未实现盈亏", height=320))
        return fig

    plot_df = plot_df.sort_values("pnl_pct", ascending=True)
    bar_colors = [GREEN if v >= 0 else RED for v in plot_df["pnl_pct"]]

    fig.add_trace(go.Bar(
        x=plot_df["pnl_pct"],
        y=plot_df["symbol"],
        orientation="h",
        marker_color=bar_colors,
        text=[
            f"${v:+,.0f}" if not math.isnan(v) else "N/A"
            for v in plot_df["pnl_dollar"]
        ],
        textposition="outside",
        textfont=dict(size=10, family="JetBrains Mono, monospace"),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "P&L: %{x:.2f}%<br>"
            "<extra></extra>"
        ),
    ))

    fig.add_vline(x=0, line_color=BORDER, line_width=1)

    fig.update_layout(_layout(
        title="各持仓未实现盈亏",
        height=max(280, len(plot_df) * 36 + 100),
        xaxis=dict(
            title="P&L %",
            ticksuffix="%",
            gridcolor=GRID,
            zerolinecolor=BORDER,
            linecolor=BORDER,
        ),
        yaxis=dict(gridcolor=GRID, linecolor=BORDER),
        showlegend=False,
    ))
    return fig


def create_signal_scorecard(df: pd.DataFrame) -> go.Figure:
    """Dark-themed table showing all positions with quant scores and signals."""

    def _fmt(val, fmt=".1f", fallback="N/A") -> str:
        try:
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return fallback
            return format(float(val), fmt)
        except (TypeError, ValueError):
            return fallback

    def _signal_color(sig: str) -> str:
        return SIGNAL_COLORS.get(sig, TEXT)

    symbols = df["symbol"].tolist()
    prices = [_fmt(v, ".2f") for v in df["current_price"]]
    quant_scores = [_fmt(v) for v in df["quant_score"]]
    ml_scores = (
        [_fmt(v) for v in df["ml_score"]]
        if "ml_score" in df.columns else ["—"] * len(df)
    )
    dyn_scores = (
        [_fmt(v) for v in df["dynamics_score"]]
        if "dynamics_score" in df.columns else ["—"] * len(df)
    )
    sig_regimes = (
        [REGIME_CN.get(str(v).lower(), str(v)) for v in df["signal_regime"]]
        if "signal_regime" in df.columns else ["—"] * len(df)
    )
    tech_scores = [_fmt(v) for v in df["tech_score"]]
    fund_scores = [_fmt(v) for v in df["fund_score"]]
    signals_raw = [str(s) for s in df["signal"]]  # English (for color lookup)
    signals = [SIGNAL_CN.get(s, s) for s in signals_raw]  # Chinese (for display)
    trend_gates = [
        "✓" if (t is True or t == 1) else "✕"
        for t in df["trend_gate"]
    ]
    opt_weights = (
        [_fmt(v) + "%" for v in df["opt_weight_pct"]]
        if "opt_weight_pct" in df.columns else ["—"] * len(df)
    )
    rec_weights = [_fmt(v) + "%" for v in df["rec_weight_pct"]] if "rec_weight_pct" in df.columns else ["—"] * len(df)
    rec_shs = (
        [str(int(v)) if not isinstance(v, float) or not math.isnan(v) else "—"
         for v in df["rec_shares"]]
        if "rec_shares" in df.columns else ["—"] * len(df)
    )
    # Actions are already in Chinese with specific share counts from _action()
    actions = [str(a) for a in df["action"]] if "action" in df.columns else ["—"] * len(df)

    # Cell fill colors for signal column (use English keys for color lookup)
    signal_fills = [_signal_color(s) for s in signals_raw]

    # Regime colour (Chinese labels)
    regime_color_map = {
        "突破": GREEN,
        "延续": BLUE,
        "中性": GOLD,
        "衰竭": RED,
        "恶化": "#8b0000",
    }
    regime_fills = [regime_color_map.get(r, TEXT) for r in sig_regimes]

    # Action colours — match by leading icon since labels are now dynamic
    def _action_color(action_str: str) -> str:
        if action_str.startswith("◆"):
            return BLUE
        if action_str.startswith("▲"):
            return GREEN
        if action_str.startswith("—"):
            return GOLD
        if action_str.startswith("📌"):
            return PURPLE       # DCA hold for core ETFs — distinct from plain hold
        if action_str.startswith("▼"):
            return RED
        if action_str.startswith("✕"):
            return "#8b0000"
        if action_str.startswith("👀"):
            return TEXT
        return TEXT

    action_fills = [_action_color(a) for a in actions]

    # Alternate row background
    n = len(symbols)
    row_fills = [CARD if i % 2 == 0 else "#1c2128" for i in range(n)]

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=["代码", "现价", "综合分", "机器学习", "动量",
                    "趋势", "技术面", "基本面",
                    "评级", "均线", "优化权重", "建议权重", "建议股数", "操作"],
            fill_color="#1c2128",
            align="center",
            font=dict(color=GOLD, size=10, family="JetBrains Mono, monospace"),
            line_color=BORDER,
            height=32,
        ),
        cells=dict(
            values=[
                symbols, prices, quant_scores, ml_scores, dyn_scores,
                sig_regimes, tech_scores, fund_scores,
                signals, trend_gates, opt_weights, rec_weights, rec_shs, actions,
            ],
            fill_color=[
                row_fills, row_fills, row_fills, row_fills, row_fills,
                regime_fills, row_fills, row_fills,
                signal_fills, row_fills, row_fills, row_fills, row_fills, action_fills,
            ],
            align="center",
            font=dict(color=TEXT, size=10, family="JetBrains Mono, monospace"),
            line_color=BORDER,
            height=28,
        ),
    )])

    fig.update_layout(_layout(
        title="信号评分卡",
        height=max(340, n * 28 + 120),
        margin=dict(l=20, r=20, t=48, b=20),
    ))
    return fig


# ── Composition charts (powered by src/portfolio/) ──────────────────────────

def create_correlation_chart(corr_matrix: pd.DataFrame) -> go.Figure:
    """Heatmap of the return correlation matrix."""
    symbols = corr_matrix.columns.tolist()
    z = corr_matrix.values

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=symbols,
        y=symbols,
        colorscale=[
            [0, GREEN],
            [0.5, GOLD],
            [0.85, RED],
            [1.0, "#ff0000"],
        ],
        zmin=-0.2,
        zmax=1.0,
        text=[[f"{v:.2f}" for v in row] for row in z],
        texttemplate="%{text}",
        textfont=dict(size=11, family="JetBrains Mono, monospace"),
        hovertemplate="%{x}↔%{y}: %{z:.3f}<extra></extra>",
        colorbar=dict(
            title="Corr",
            titlefont=dict(size=10),
            tickfont=dict(size=9),
            thickness=12,
        ),
    ))
    fig.update_layout(_layout(
        title="收益率相关性矩阵 (252日)",
        height=400,
        xaxis=dict(side="bottom"),
    ))
    return fig


def create_concentration_chart(
    sector_weights: dict[str, float],
    asset_type: dict[str, float],
    geo_weights: dict[str, float],
) -> go.Figure:
    """Treemap showing sector, geography, and asset-type decomposition."""
    fig = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "domain"}, {"type": "domain"}, {"type": "domain"}]],
        subplot_titles=["行业分布", "地域分布", "资产类型"],
    )

    # Sector pie
    sec_labels = list(sector_weights.keys())
    sec_values = list(sector_weights.values())
    fig.add_trace(go.Pie(
        labels=sec_labels, values=sec_values, name="Sector",
        marker=dict(line=dict(color=BG, width=2)),
        textfont=dict(size=9, family="JetBrains Mono, monospace"),
        hole=0.4,
    ), row=1, col=1)

    # Geo pie
    geo_labels = list(geo_weights.keys())
    geo_values = list(geo_weights.values())
    fig.add_trace(go.Pie(
        labels=geo_labels, values=geo_values, name="Geo",
        marker=dict(line=dict(color=BG, width=2)),
        textfont=dict(size=9, family="JetBrains Mono, monospace"),
        hole=0.4,
    ), row=1, col=2)

    # Asset type pie
    at_labels = list(asset_type.keys())
    at_values = list(asset_type.values())
    fig.add_trace(go.Pie(
        labels=at_labels, values=at_values, name="Type",
        marker=dict(
            colors=[BLUE, GREEN, GOLD],
            line=dict(color=BG, width=2),
        ),
        textfont=dict(size=9, family="JetBrains Mono, monospace"),
        hole=0.4,
    ), row=1, col=3)

    fig.update_layout(_layout(
        title="投资组合构成",
        height=400,
        showlegend=False,
    ))
    return fig


def create_stress_chart(stress: dict[str, float]) -> go.Figure:
    """Horizontal bar chart of portfolio stress test scenarios."""
    scenarios = list(stress.keys())
    impacts = list(stress.values())

    fig = go.Figure(go.Bar(
        x=impacts,
        y=scenarios,
        orientation="h",
        marker_color=[RED if v < -15 else GOLD if v < -8 else GREEN for v in impacts],
        text=[f"{v:+.1f}%" for v in impacts],
        textposition="outside",
        textfont=dict(size=10, family="JetBrains Mono, monospace"),
    ))
    fig.add_vline(x=0, line_color=BORDER, line_width=1)
    fig.update_layout(_layout(
        title="压力测试 — 组合影响 %",
        height=360,
        xaxis=dict(title="Portfolio Impact %", ticksuffix="%"),
        showlegend=False,
    ))
    return fig


def create_overlap_chart(
    effective: dict[str, float],
    direct_holdings: dict[str, float],
) -> go.Figure:
    """Stacked bar showing direct vs indirect (ETF pass-through) exposure."""
    symbols = []
    direct_vals = []
    indirect_vals = []

    for sym, eff in list(effective.items())[:12]:
        direct = direct_holdings.get(sym, 0)
        indirect = max(0, eff - direct)
        if eff < 0.5:
            continue
        symbols.append(sym)
        direct_vals.append(direct)
        indirect_vals.append(round(indirect, 1))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Direct",
        y=symbols, x=direct_vals,
        orientation="h",
        marker_color=BLUE,
        text=[f"{v:.0f}" for v in direct_vals],
        textposition="inside",
        textfont=dict(size=9),
    ))
    fig.add_trace(go.Bar(
        name="Via ETFs",
        y=symbols, x=indirect_vals,
        orientation="h",
        marker_color=PURPLE,
        text=[f"+{v:.1f}" for v in indirect_vals],
        textposition="inside",
        textfont=dict(size=9),
    ))
    fig.update_layout(_layout(
        title="有效持仓敞口 (等效股数)",
        height=360,
        barmode="stack",
        xaxis=dict(title="Share-equivalents"),
        legend=dict(
            orientation="h", y=1.05, x=0.5, xanchor="center",
            font=dict(size=10),
        ),
    ))
    return fig


# ── Universe scan results ─────────────────────────────────────────────────────

_UNIVERSE_CACHE = Path(__file__).parent / "data" / "cache" / "universe_scores.json"


def _load_universe_scan_results(
    current_holdings: set[str],
) -> Optional[tuple[list[dict], str]]:
    """Load cached universe scan results, filtering out already-held symbols.

    Returns (results, timestamp) or None if cache missing / stale (>48h).
    """
    import json
    from datetime import datetime, timezone

    if not _UNIVERSE_CACHE.exists():
        return None

    try:
        payload = json.loads(_UNIVERSE_CACHE.read_text())
        ts_str = payload.get("timestamp", "")
        ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        age_hours = (datetime.now(timezone.utc) - ts).total_seconds() / 3600
        if age_hours > 48:
            return None

        results = [
            r for r in payload.get("results", [])
            if r.get("symbol") not in current_holdings
        ]
        return results, ts_str
    except Exception:
        return None


def create_opportunities_table(results: list[dict]) -> go.Figure:
    """Plotly table showing top universe scan opportunities."""
    if not results:
        fig = go.Figure()
        fig.add_annotation(
            x=0.5, y=0.5, xref="paper", yref="paper",
            text="暂无扫描结果 — 点击上方「扫描标普500」按钮开始",
            showarrow=False, font=dict(color=TEXT, size=13),
        )
        fig.update_layout(_layout(title="发现机会 (全市场扫描)", height=200))
        return fig

    symbols = [r["symbol"] for r in results]
    scores = [str(r.get("final_score", "N/A")) for r in results]
    signals = [r.get("signal", "—") for r in results]
    sectors = [r.get("sector", "—") for r in results]
    prices = [f"${r['price']:,.2f}" if r.get("price") else "—" for r in results]
    changes = [f"{r['change_pct']:+.2f}%" if r.get("change_pct") is not None else "—" for r in results]
    mcaps = [f"${r['market_cap_b']:.0f}B" if r.get("market_cap_b") else "—" for r in results]

    signal_fills = [SIGNAL_COLORS.get(s, TEXT) for s in signals]
    n = len(symbols)
    row_fills = [CARD if i % 2 == 0 else "#1c2128" for i in range(n)]

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=["代码", "评分", "信号", "行业", "现价", "涨跌%", "市值"],
            fill_color="#1c2128",
            align="center",
            font=dict(color=GOLD, size=11, family="JetBrains Mono, monospace"),
            line_color=BORDER,
            height=32,
        ),
        cells=dict(
            values=[symbols, scores, signals, sectors, prices, changes, mcaps],
            fill_color=[row_fills, row_fills, signal_fills, row_fills, row_fills, row_fills, row_fills],
            align="center",
            font=dict(color=TEXT, size=10, family="JetBrains Mono, monospace"),
            line_color=BORDER,
            height=28,
        ),
    )])

    fig.update_layout(_layout(
        title="发现机会 (全市场扫描)",
        height=max(280, n * 28 + 120),
        margin=dict(l=20, r=20, t=48, b=20),
    ))
    return fig


# ── Layout ────────────────────────────────────────────────────────────────────

def build_portfolio_tab() -> html.Div:
    """Build the static portfolio tab layout pre-loaded with user holdings."""
    holding_symbols = set(USER_HOLDINGS.keys())

    # Holdings: only actual positions
    holdings_rows = [
        {"symbol": sym, "shares": shares, "avg_cost": avg_cost}
        for sym, (shares, avg_cost) in USER_HOLDINGS.items()
    ]

    # Watchlist: stocks being monitored (no positions)
    watchlist_rows = [
        {"symbol": sym}
        for sym in WATCHLIST
        if sym not in holding_symbols
    ]

    # Combined for data fetch (kept for backward compat with data pipeline)
    default_rows = holdings_rows + [
        {"symbol": sym, "shares": 0, "avg_cost": 0}
        for sym in WATCHLIST
        if sym not in holding_symbols
    ]

    return html.Div([
        # KPI row
        dbc.Row([
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.Div([
                        html.P(
                            label,
                            style={
                                "fontSize": "11px",
                                "color": TEXT,
                                "marginBottom": "4px",
                                "textTransform": "uppercase",
                                "letterSpacing": "0.05em",
                                "display": "inline",
                            },
                        ),
                        html.Span(
                            " ℹ️",
                            id=f"kpi-tip-{i}",
                            style={"cursor": "pointer", "fontSize": "10px"},
                        ),
                        dbc.Tooltip(
                            tooltip,
                            target=f"kpi-tip-{i}",
                            placement="top",
                            style={"fontSize": "11px"},
                        ),
                    ]),
                    html.H4(
                        "—",
                        id=f"port-kpi-{i}",
                        style={
                            "color": TEXT,
                            "margin": 0,
                            "fontWeight": 700,
                            "fontFamily": "JetBrains Mono, monospace",
                        },
                    ),
                ]), style={
                    "backgroundColor": CARD,
                    "border": f"1px solid {BORDER}",
                    "borderRadius": "8px",
                }),
                width=4,
            )
            for i, (label, tooltip) in enumerate([
                ("总收益率", "所有持仓的未实现盈亏之和除以总成本"),
                ("风险等级", "基于持仓综合评分和市场波动率评估的整体风险水平"),
                ("持仓健康", "根据组合结构警告数量和平均评分综合判定"),
            ])
        ], className="mb-3"),

        # Loading hint + last refresh timestamp
        html.Div(
            id="refresh-status-bar",
            children=html.Div([
                html.Span(
                    "⏳ 正在自动加载数据，请稍候约30-60秒...",
                    style={"color": GOLD, "fontSize": "12px"},
                ),
            ]),
            style={
                "fontFamily": "JetBrains Mono, monospace",
                "marginBottom": "8px",
                "padding": "6px 12px",
                "backgroundColor": CARD,
                "borderRadius": "6px",
                "border": f"1px solid {BORDER}",
            },
        ),

        # Market status banner (populated dynamically by refresh callback)
        html.Div(id="market-status-banner"),

        # Risk tier legend (beginner-friendly 3-tier system)
        dbc.Card([
            dbc.CardBody([
                html.H6("📊 风险等级说明", style={"color": GOLD, "fontWeight": 600, "fontSize": "12px", "marginBottom": "8px"}),
                html.Div([
                    html.Span("🟢 安全持有", style={"color": GREEN, "fontSize": "12px", "marginRight": "6px", "fontWeight": 600}),
                    html.Span("综合分≥55  ", style={"color": TEXT, "fontSize": "10px", "marginRight": "16px"}),
                    html.Span("🟡 注意观察", style={"color": GOLD, "fontSize": "12px", "marginRight": "6px", "fontWeight": 600}),
                    html.Span("40-54  ", style={"color": TEXT, "fontSize": "10px", "marginRight": "16px"}),
                    html.Span("🔴 风险警示", style={"color": RED, "fontSize": "12px", "marginRight": "6px", "fontWeight": 600}),
                    html.Span("<40", style={"color": TEXT, "fontSize": "10px"}),
                ], style={
                    "fontFamily": "JetBrains Mono, monospace",
                    "display": "flex",
                    "alignItems": "center",
                    "flexWrap": "wrap",
                    "gap": "4px",
                }),
                html.P(
                    "评分基于技术面 + 基本面 + 机器学习综合分析。"
                    "风险等级帮助识别需要关注的持仓，而非精确预测涨跌。"
                    "置信度反映模型对当前判断的把握程度。",
                    style={"color": GRID, "fontSize": "10px", "margin": "6px 0 0 0",
                           "fontFamily": "JetBrains Mono, monospace"},
                ),
            ]),
        ], style={
            "backgroundColor": CARD,
            "border": f"1px solid {BORDER}",
            "borderRadius": "8px",
            "marginBottom": "12px",
        }),

        # Import section
        build_import_section(),

        # Holdings table + controls
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col(
                        html.H6(
                            "📊 我的持仓",
                            style={"color": GOLD, "fontWeight": 600, "marginBottom": "12px"},
                        ),
                        width="auto",
                    ),
                    dbc.Col(
                        dbc.ButtonGroup([
                            dbc.Button(
                                "+ 添加",
                                id="add-row-btn",
                                size="sm",
                                color="secondary",
                                outline=True,
                                style={"fontFamily": "JetBrains Mono, monospace", "fontSize": "11px"},
                            ),
                            dbc.Button(
                                "⟳ 刷新数据",
                                id="refresh-portfolio-btn",
                                size="sm",
                                color="primary",
                                outline=True,
                                style={"fontFamily": "JetBrains Mono, monospace", "fontSize": "11px"},
                            ),
                        ]),
                        width="auto",
                        className="ms-auto",
                    ),
                ], align="center"),

                # Toggle detail columns
                dbc.Button(
                    "📋 显示详情", id="toggle-detail-btn",
                    size="sm", color="link",
                    style={"fontSize": "11px", "marginBottom": "4px", "color": BLUE},
                ),

                DataTable(
                    id="portfolio-table",
                    columns=[
                        {"name": "代码", "id": "symbol", "type": "text", "editable": True},
                        {"name": "现价", "id": "current_price", "type": "numeric", "editable": False},
                        {"name": "涨跌%", "id": "change_pct", "type": "numeric", "editable": False},
                        {"name": "风险等级", "id": "risk_tier", "type": "text", "editable": False},
                        {"name": "置信度", "id": "confidence_level", "type": "text", "editable": False},
                        {"name": "操作", "id": "action", "type": "text", "editable": False},
                        # Detail columns (hidden by default, shown via toggle)
                        {"name": "持股数", "id": "shares", "type": "numeric", "editable": True},
                        {"name": "成本价", "id": "avg_cost", "type": "numeric", "editable": True},
                        {"name": "市值", "id": "market_value", "type": "numeric", "editable": False},
                        {"name": "盈亏($)", "id": "pnl_dollar", "type": "numeric", "editable": False},
                        {"name": "盈亏(%)", "id": "pnl_pct", "type": "numeric", "editable": False},
                        {"name": "综合分", "id": "quant_score", "type": "numeric", "editable": False},
                        {"name": "目标价", "id": "target_price", "type": "numeric", "editable": False},
                        {"name": "上涨空间", "id": "upside_pct", "type": "numeric", "editable": False},
                    ],
                    hidden_columns=["shares", "avg_cost", "market_value", "pnl_dollar",
                                    "pnl_pct", "quant_score", "target_price", "upside_pct"],
                    data=holdings_rows,
                    row_deletable=True,
                    row_selectable=False,
                    style_table={
                        "overflowX": "auto",
                        "borderRadius": "6px",
                        "border": f"1px solid {BORDER}",
                    },
                    style_data={
                        "backgroundColor": CARD,
                        "color": TEXT,
                        "fontFamily": "JetBrains Mono, monospace",
                        "fontSize": "12px",
                        "border": f"1px solid {BORDER}",
                    },
                    style_header={
                        "backgroundColor": "#1c2128",
                        "color": GOLD,
                        "fontWeight": "600",
                        "fontFamily": "JetBrains Mono, monospace",
                        "fontSize": "11px",
                        "border": f"1px solid {BORDER}",
                        "textTransform": "uppercase",
                        "letterSpacing": "0.05em",
                    },
                    style_cell={
                        "textAlign": "center",
                        "padding": "8px 12px",
                        "minWidth": "70px",
                    },
                    style_data_conditional=[
                        {
                            "if": {"state": "active"},
                            "backgroundColor": "#1c2128",
                            "border": f"1px solid {BLUE}",
                        },
                        # Green for positive P&L
                        {
                            "if": {
                                "filter_query": "{pnl_pct} > 0",
                                "column_id": ["pnl_pct", "pnl_dollar"],
                            },
                            "color": GREEN,
                        },
                        # Red for negative P&L
                        {
                            "if": {
                                "filter_query": "{pnl_pct} < 0",
                                "column_id": ["pnl_pct", "pnl_dollar"],
                            },
                            "color": RED,
                        },
                        # Risk tier colours
                        {
                            "if": {
                                "filter_query": '{risk_tier} contains "安全"',
                                "column_id": "risk_tier",
                            },
                            "color": GREEN,
                            "fontWeight": "bold",
                        },
                        {
                            "if": {
                                "filter_query": '{risk_tier} contains "注意"',
                                "column_id": "risk_tier",
                            },
                            "color": GOLD,
                            "fontWeight": "bold",
                        },
                        {
                            "if": {
                                "filter_query": '{risk_tier} contains "风险"',
                                "column_id": "risk_tier",
                            },
                            "color": RED,
                            "fontWeight": "bold",
                        },
                        # Confidence colours
                        {
                            "if": {
                                "filter_query": '{confidence_level} contains "高"',
                                "column_id": "confidence_level",
                            },
                            "color": GREEN,
                        },
                        {
                            "if": {
                                "filter_query": '{confidence_level} contains "中"',
                                "column_id": "confidence_level",
                            },
                            "color": GOLD,
                        },
                        {
                            "if": {
                                "filter_query": '{confidence_level} contains "低"',
                                "column_id": "confidence_level",
                            },
                            "color": RED,
                        },
                        # Change % green/red
                        {
                            "if": {
                                "filter_query": "{change_pct} > 0",
                                "column_id": "change_pct",
                            },
                            "color": GREEN,
                        },
                        {
                            "if": {
                                "filter_query": "{change_pct} < 0",
                                "column_id": "change_pct",
                            },
                            "color": RED,
                        },
                        # Upside % green/red
                        {
                            "if": {
                                "filter_query": "{upside_pct} > 0",
                                "column_id": "upside_pct",
                            },
                            "color": GREEN,
                        },
                        {
                            "if": {
                                "filter_query": "{upside_pct} < 0",
                                "column_id": "upside_pct",
                            },
                            "color": RED,
                        },
                        # Dim read-only columns slightly for non-editable feel
                        {
                            "if": {"column_editable": False},
                            "backgroundColor": "#12171e",
                        },
                    ],
                    page_action="none",
                ),
            ]),
        ], style={
            "backgroundColor": CARD,
            "border": f"1px solid {BORDER}",
            "borderRadius": "8px",
            "marginBottom": "16px",
        }),

        # Watchlist table (monitoring, read-only scores)
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col(
                        html.H6(
                            "👀 观察列表",
                            style={"color": BLUE, "fontWeight": 600, "marginBottom": "12px"},
                        ),
                        width="auto",
                    ),
                    dbc.Col(
                        dbc.Button(
                            "+ 添加观察",
                            id="add-watchlist-btn",
                            size="sm",
                            color="secondary",
                            outline=True,
                            style={"fontFamily": "JetBrains Mono, monospace", "fontSize": "11px"},
                        ),
                        width="auto",
                        className="ms-auto",
                    ),
                ], align="center"),
                DataTable(
                    id="watchlist-table",
                    columns=[
                        {"name": "代码", "id": "symbol", "type": "text", "editable": True},
                        {"name": "现价", "id": "current_price", "type": "numeric", "editable": False},
                        {"name": "综合分", "id": "quant_score", "type": "numeric", "editable": False},
                        {"name": "评级", "id": "signal", "type": "text", "editable": False},
                        {"name": "操作", "id": "action", "type": "text", "editable": False},
                        {"name": "目标价", "id": "target_price", "type": "numeric", "editable": False},
                        {"name": "上涨空间", "id": "upside_pct", "type": "numeric", "editable": False},
                    ],
                    data=watchlist_rows,
                    row_deletable=True,
                    style_table={
                        "overflowX": "auto",
                        "borderRadius": "6px",
                        "border": f"1px solid {BORDER}",
                    },
                    style_data={
                        "backgroundColor": CARD,
                        "color": TEXT,
                        "fontFamily": "JetBrains Mono, monospace",
                        "fontSize": "12px",
                        "border": f"1px solid {BORDER}",
                    },
                    style_header={
                        "backgroundColor": "#1c2128",
                        "color": BLUE,
                        "fontWeight": "600",
                        "fontFamily": "JetBrains Mono, monospace",
                        "fontSize": "11px",
                        "border": f"1px solid {BORDER}",
                        "textTransform": "uppercase",
                        "letterSpacing": "0.05em",
                    },
                    style_cell={
                        "textAlign": "center",
                        "padding": "8px 12px",
                        "minWidth": "70px",
                    },
                    style_data_conditional=[
                        {"if": {"state": "active"}, "backgroundColor": "#1c2128", "border": f"1px solid {BLUE}"},
                        {"if": {"filter_query": '{signal} contains "买入"', "column_id": "signal"}, "color": GREEN, "fontWeight": "bold"},
                        {"if": {"filter_query": '{signal} contains "卖出"', "column_id": "signal"}, "color": RED, "fontWeight": "bold"},
                        {"if": {"filter_query": '{signal} = "持有"', "column_id": "signal"}, "color": GOLD},
                        {"if": {"filter_query": '{signal} = "回避"', "column_id": "signal"}, "color": "#8b0000", "fontWeight": "bold"},
                        {"if": {"filter_query": "{upside_pct} > 0", "column_id": "upside_pct"}, "color": GREEN},
                        {"if": {"filter_query": "{upside_pct} < 0", "column_id": "upside_pct"}, "color": RED},
                        {"if": {"column_editable": False}, "backgroundColor": "#12171e"},
                    ],
                    page_action="none",
                ),
            ]),
        ], style={
            "backgroundColor": CARD,
            "border": f"1px solid {BORDER}",
            "borderRadius": "8px",
            "marginBottom": "16px",
        }),

        # AI Analysis section
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col(
                        html.H6(
                            "AI 深度分析",
                            style={"color": GOLD, "fontWeight": 600, "marginBottom": 0},
                        ),
                        width="auto",
                    ),
                    dbc.Col(
                        dbc.InputGroup([
                            dbc.Select(
                                id="ai-analysis-select",
                                options=[
                                    {"label": f"{sym} (持仓)", "value": sym}
                                    for sym in USER_HOLDINGS
                                ] + [
                                    {"label": "── 观察列表 ──", "value": "", "disabled": True},
                                ] + [
                                    {"label": sym, "value": sym}
                                    for sym in WATCHLIST
                                    if sym not in USER_HOLDINGS
                                ],
                                placeholder="选择股票...",
                                style={
                                    "backgroundColor": "#1c2128",
                                    "color": TEXT,
                                    "border": f"1px solid {BORDER}",
                                    "fontFamily": "JetBrains Mono, monospace",
                                    "fontSize": "12px",
                                    "maxWidth": "180px",
                                },
                            ),
                            dbc.Input(
                                id="ai-analysis-symbol",
                                placeholder="或输入代码",
                                type="text",
                                style={
                                    "backgroundColor": "#1c2128",
                                    "color": TEXT,
                                    "border": f"1px solid {BORDER}",
                                    "fontFamily": "JetBrains Mono, monospace",
                                    "fontSize": "12px",
                                    "maxWidth": "120px",
                                },
                            ),
                            dbc.Button(
                                "🤖 运行AI深度分析",
                                id="ai-analysis-btn",
                                color="warning",
                                outline=True,
                                size="sm",
                                style={
                                    "fontFamily": "JetBrains Mono, monospace",
                                    "fontSize": "11px",
                                },
                            ),
                        ], size="sm"),
                        width="auto",
                        className="ms-auto",
                    ),
                ], align="center", className="mb-2"),
                dbc.Row([
                    dbc.Col(
                        dbc.Button(
                            "🤖 一键分析全部持仓",
                            id="ai-portfolio-btn",
                            color="success",
                            outline=True,
                            size="sm",
                            style={"fontFamily": "JetBrains Mono, monospace", "fontSize": "11px"},
                        ),
                        width="auto",
                    ),
                ], className="mb-2"),
                html.P(
                    "单股分析：选择或输入代码后点击「运行AI深度分析」。"
                    "全持仓分析：一键分析所有持仓股票并生成综合建议。每只约¥0.1-0.3。",
                    style={
                        "fontSize": "10px",
                        "color": GRID,
                        "margin": 0,
                        "fontFamily": "JetBrains Mono, monospace",
                    },
                ),
                html.Div(
                    id="ai-analysis-output",
                    style={"marginTop": "12px"},
                ),
                # Polling interval for async AI results (disabled by default)
                dcc.Interval(
                    id="ai-poll-interval",
                    interval=3000,
                    max_intervals=0,  # disabled until analysis starts
                    n_intervals=0,
                ),
                dcc.Store(id="ai-poll-symbol", data=""),
            ]),
        ], style={
            "backgroundColor": CARD,
            "border": f"1px solid {BORDER}",
            "borderRadius": "8px",
            "marginBottom": "16px",
        }),

        # Charts
        dcc.Loading(
            type="circle",
            color=BLUE,
            children=[
                dbc.Row([
                    dbc.Col(dcc.Graph(
                        id="allocation-chart",
                        config={"displayModeBar": False},
                        figure=go.Figure(layout=_layout(
                            title="当前 vs 建议配置",
                            height=420,
                        )),
                    ), width=12),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(
                        id="pnl-chart",
                        config={"displayModeBar": False},
                        figure=go.Figure(layout=_layout(
                            title="各持仓未实现盈亏",
                            height=320,
                        )),
                    ), width=12),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(
                        id="scorecard-chart",
                        config={"displayModeBar": False},
                        figure=go.Figure(layout=_layout(
                            title="信号评分卡",
                            height=340,
                        )),
                    ), width=12),
                ], className="mb-3"),
                # ── Composition analysis panels ──
                dbc.Row([
                    dbc.Col(dcc.Graph(
                        id="correlation-chart",
                        config={"displayModeBar": False},
                        figure=go.Figure(layout=_layout(
                            title="相关性矩阵",
                            height=400,
                        )),
                    ), width=6),
                    dbc.Col(dcc.Graph(
                        id="concentration-chart",
                        config={"displayModeBar": False},
                        figure=go.Figure(layout=_layout(
                            title="投资组合构成",
                            height=400,
                        )),
                    ), width=6),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(
                        id="stress-chart",
                        config={"displayModeBar": False},
                        figure=go.Figure(layout=_layout(
                            title="压力测试情景",
                            height=360,
                        )),
                    ), width=6),
                    dbc.Col(dcc.Graph(
                        id="overlap-chart",
                        config={"displayModeBar": False},
                        figure=go.Figure(layout=_layout(
                            title="ETF重叠与有效敞口",
                            height=360,
                        )),
                    ), width=6),
                ], className="mb-3"),
                # ── Composition warnings ──
                html.Div(
                    id="composition-warnings",
                    style={"minHeight": "20px", "marginBottom": "12px"},
                ),
                # ── Universe scan opportunities ──
                dbc.Row([
                    dbc.Col([
                        dbc.Row([
                            dbc.Col(
                                html.H6(
                                    "全市场扫描",
                                    style={"color": GOLD, "fontWeight": 600, "margin": 0},
                                ),
                                width="auto",
                            ),
                            dbc.Col(
                                dbc.Button(
                                    "🔍 扫描标普500",
                                    id="scan-universe-btn",
                                    size="sm",
                                    color="info",
                                    outline=True,
                                    style={
                                        "fontFamily": "JetBrains Mono, monospace",
                                        "fontSize": "11px",
                                    },
                                ),
                                width="auto",
                                className="ms-auto",
                            ),
                        ], align="center", className="mb-2"),
                        html.Div(
                            id="scan-status",
                            style={
                                "fontSize": "11px",
                                "color": TEXT,
                                "fontFamily": "JetBrains Mono, monospace",
                                "marginBottom": "8px",
                            },
                        ),
                        dcc.Graph(
                            id="opportunities-chart",
                            config={"displayModeBar": False},
                            figure=go.Figure(layout=_layout(
                                title="发现机会 (全市场扫描)",
                                height=200,
                            )),
                        ),
                    ], width=12),
                ], className="mb-3"),
            ],
        ),

        # Data stores
        dcc.Store(id="portfolio-data-store"),
        dcc.Store(id="portfolio-holdings-store", storage_type="local"),

        # Auto-refresh on page load (fires once after 1.5s)
        dcc.Interval(
            id="auto-refresh-interval",
            interval=1500,   # ms — slight delay so localStorage restores first
            max_intervals=1, # fire once then stop
            n_intervals=0,
        ),
    ], style={"padding": "8px 0"})


# ── Callbacks ─────────────────────────────────────────────────────────────────

def register_portfolio_callbacks(app: dash.Dash) -> None:
    """Register all portfolio tab callbacks on the Dash app."""

    # Register file import callbacks (CSV / Excel / screenshot)
    register_import_callbacks(app)

    # Callback 1: Persist holdings to localStorage
    @app.callback(
        Output("portfolio-holdings-store", "data"),
        Input("portfolio-table", "data"),
    )
    def persist_holdings(table_data):
        return table_data

    # Callback 2: Restore holdings from localStorage on load
    @app.callback(
        Output("portfolio-table", "data"),
        Input("portfolio-holdings-store", "data"),
        prevent_initial_call=False,
    )
    def restore_holdings(stored_data):
        # Default: USER_HOLDINGS only (no watchlist)
        defaults = [
            {"symbol": sym, "shares": shares, "avg_cost": avg_cost}
            for sym, (shares, avg_cost) in USER_HOLDINGS.items()
        ]

        if not stored_data:
            return defaults

        # Filter to only rows with shares > 0 (holdings only)
        holdings_only = [
            r for r in stored_data
            if float(r.get("shares") or 0) > 0
        ]
        if not holdings_only:
            return defaults

        return holdings_only

    # Callback: Toggle detail columns visibility
    @app.callback(
        Output("portfolio-table", "hidden_columns"),
        Output("toggle-detail-btn", "children"),
        Input("toggle-detail-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def toggle_detail_columns(n_clicks):
        detail_cols = ["shares", "avg_cost", "market_value", "pnl_dollar",
                       "pnl_pct", "quant_score", "target_price", "upside_pct"]
        if n_clicks and n_clicks % 2 == 1:
            return [], "📋 隐藏详情"
        return detail_cols, "📋 显示详情"


    # Callback 3: Add a blank row
    @app.callback(
        Output("portfolio-table", "data", allow_duplicate=True),
        Input("add-row-btn", "n_clicks"),
        State("portfolio-table", "data"),
        prevent_initial_call=True,
    )
    def add_row(n_clicks, current_data):
        if n_clicks is None:
            return current_data or []
        rows = list(current_data or [])
        rows.append({"symbol": "", "shares": 0, "avg_cost": 0})
        return rows

    # Callback 3b: Add a watchlist row
    @app.callback(
        Output("watchlist-table", "data", allow_duplicate=True),
        Input("add-watchlist-btn", "n_clicks"),
        State("watchlist-table", "data"),
        prevent_initial_call=True,
    )
    def add_watchlist_row(n_clicks, current_data):
        if n_clicks is None:
            return current_data or []
        rows = list(current_data or [])
        rows.append({"symbol": ""})
        return rows

    # Callback 4: Refresh prices + compute everything (full pipeline)
    @app.callback(
        Output("portfolio-data-store", "data"),
        Output("portfolio-table", "data", allow_duplicate=True),
        Output("watchlist-table", "data"),
        Output("allocation-chart", "figure"),
        Output("pnl-chart", "figure"),
        Output("scorecard-chart", "figure"),
        Output("correlation-chart", "figure"),
        Output("concentration-chart", "figure"),
        Output("stress-chart", "figure"),
        Output("overlap-chart", "figure"),
        Output("composition-warnings", "children"),
        Output("opportunities-chart", "figure"),
        Output("port-kpi-0", "children"),
        Output("port-kpi-1", "children"),
        Output("port-kpi-2", "children"),
        Output("refresh-status-bar", "children"),
        Output("market-status-banner", "children"),
        Input("refresh-portfolio-btn", "n_clicks"),
        Input("auto-refresh-interval", "n_intervals"),
        State("portfolio-table", "data"),
        State("watchlist-table", "data"),
        prevent_initial_call=True,
    )
    def refresh_portfolio(n_clicks, n_intervals, table_data, watchlist_data):
        from datetime import datetime as _dt

        empty_fig = go.Figure(layout=_layout(height=320))
        empty_opp = go.Figure(layout=_layout(
            title="发现机会 (全市场扫描)", height=200,
        ))
        loading_msg = html.Span("⏳ 加载中...", style={"color": GOLD, "fontSize": "12px"})
        empty_wl = watchlist_data or []

        if not table_data:
            return (None, table_data, empty_wl) + (empty_fig,) * 7 + (html.Div(),) + (empty_opp,) + ("—",) * 4 + (loading_msg,)

        # Build combined fetch list: holdings + watchlist
        holdings_input = [
            {
                "symbol": str(r.get("symbol", "")).strip().upper(),
                "shares": r.get("shares", 0),
                "avg_cost": r.get("avg_cost", 0),
            }
            for r in table_data
            if str(r.get("symbol", "")).strip()
        ]
        watchlist_input = [
            {
                "symbol": str(r.get("symbol", "")).strip().upper(),
                "shares": 0,
                "avg_cost": 0,
            }
            for r in (watchlist_data or [])
            if str(r.get("symbol", "")).strip()
            and str(r.get("symbol", "")).strip().upper() not in {
                h["symbol"] for h in holdings_input
            }
        ]
        all_symbols = holdings_input + watchlist_input

        df = fetch_portfolio_data(all_symbols)
        if df.empty:
            return (None, table_data, empty_wl) + (empty_fig,) * 7 + (html.Div(),) + (empty_opp,) + ("—",) * 4 + (loading_msg,)

        df = compute_recommendations(df)
        df_holdings = df[df["shares"] > 0].copy()
        df_watchlist = df[df["shares"] <= 0].copy()

        # ── Charts: based on HOLDINGS only for portfolio analysis ─────────
        alloc_fig = create_allocation_chart(df_holdings)
        pnl_fig = create_pnl_chart(df_holdings)
        scorecard_fig = create_signal_scorecard(df)  # Full scorecard shows all

        # ── Composition analysis (HOLDINGS ONLY) ─────────────────────────
        try:
            from src.portfolio.composition import analyze_composition
            from src.portfolio.rebalancer import compute_rebalance
            from src.data.regime import detect_market_regime

            # Build dicts from holdings only
            hold_dict = dict(zip(df_holdings["symbol"], df_holdings["shares"]))
            price_dict = dict(zip(df["symbol"], df["current_price"]))
            quant_dict = dict(zip(df["symbol"], df["quant_score"]))

            # Run composition analysis
            comp = analyze_composition(
                holdings=hold_dict,
                prices=price_dict,
                cash_balance=CASH_BALANCE_USD,
            )

            # Detect market regime
            try:
                regime = detect_market_regime()
                regime_name = regime.regime
                regime_sc = regime.regime_score
            except Exception:
                regime_name = "RANGING"
                regime_sc = 0.0

            # Sector / beta info for rebalancer
            sector_dict: dict[str, str] = {}
            beta_dict: dict[str, float] = {}
            for _, row in df.iterrows():
                sym = row["symbol"]
                # yfinance info isn't stored in df; use defaults
                from src.portfolio.composition import _SECTOR_MAP
                sector_dict[sym] = _SECTOR_MAP.get(sym, "Unknown")
                beta_dict[sym] = 1.0  # conservative default

            # Run rebalancer
            rebal = compute_rebalance(
                holdings=hold_dict,
                prices=price_dict,
                quant_scores={k: v for k, v in quant_dict.items() if not math.isnan(v)},
                sectors=sector_dict,
                betas=beta_dict,
                regime=regime_name,
                regime_score=regime_sc,
                cash_balance=CASH_BALANCE_USD,
                portfolio_nav=df_holdings["market_value"].sum() + CASH_BALANCE_USD,
            )

            # Build composition charts
            corr_fig = (
                create_correlation_chart(comp.correlation.matrix)
                if comp.correlation else empty_fig
            )
            conc_fig = create_concentration_chart(
                comp.sector_weights, comp.asset_type, comp.geo_weights,
            )
            stress_fig = create_stress_chart(rebal.portfolio_stress)
            overlap_fig = create_overlap_chart(
                comp.effective_exposures, hold_dict,
            )

            # Warnings panel
            all_warnings = comp.warnings + rebal.warnings
            if all_warnings:
                warnings_div = html.Div([
                    dbc.Alert([
                        html.Strong(f"⚠ {len(all_warnings)} 条组合风险提示  "),
                        html.Span(f"| 市场环境: {regime_name} ({regime_sc:+.0f}) "
                                  f"| HHI: {comp.concentration.hhi:.0f} "
                                  f"({comp.concentration.level})"
                                  f"| Diversification ratio: "
                                  f"{comp.correlation.diversification_ratio:.2f}"
                                  if comp.correlation else ""),
                        html.Ul([
                            html.Li(w, style={"fontSize": "12px"})
                            for w in all_warnings
                        ], style={"marginTop": "8px", "marginBottom": 0}),
                    ], color="warning", style={
                        "backgroundColor": "#1c1c00",
                        "border": f"1px solid {GOLD}",
                        "color": GOLD,
                        "fontSize": "13px",
                        "fontFamily": "JetBrains Mono, monospace",
                    }),
                ])
            else:
                warnings_div = html.Div(
                    dbc.Alert(
                        "✓ 投资组合结构健康",
                        color="success",
                        style={
                            "backgroundColor": "#001c00",
                            "border": f"1px solid {GREEN}",
                            "color": GREEN,
                            "fontSize": "13px",
                        },
                    ),
                )
        except Exception as exc:
            logger.warning("Composition analysis failed: %s", exc)
            corr_fig = conc_fig = stress_fig = overlap_fig = empty_fig
            warnings_div = html.Div(
                dbc.Alert(
                    f"组合分析出错: {exc}",
                    color="danger",
                    style={"fontSize": "12px"},
                ),
            )

        # ── Universe scan opportunities ────────────────────────────────────
        holding_syms = set(df["symbol"].tolist())
        scan_data = _load_universe_scan_results(holding_syms)
        if scan_data:
            opp_fig = create_opportunities_table(scan_data[0])
        else:
            opp_fig = create_opportunities_table([])

        # ── Build enriched tables ─────────────────────────────────────────
        def _safe_round(val, n=2):
            if val is None:
                return None
            try:
                f = float(val)
                return round(f, n) if not math.isnan(f) else None
            except (TypeError, ValueError):
                return None

        def _upside(price_f, target_f):
            if price_f and target_f and price_f > 0:
                return round((target_f - price_f) / price_f * 100, 1)
            return None

        # Holdings enriched table (with P&L)
        enriched_holdings = []
        for _, row in df_holdings.iterrows():
            price_f = _safe_round(row.get("current_price"))
            target_f = _safe_round(row.get("target_price"))
            enriched_holdings.append({
                "symbol": row["symbol"],
                "current_price": price_f,
                "change_pct": _safe_round(row.get("change_pct"), 2),
                "risk_tier": str(row.get("risk_tier", "")),
                "confidence_level": str(row.get("confidence_level", "")),
                "action": str(row.get("action", "持有无忧")),
                # Detail columns (hidden by default)
                "shares": float(row.get("shares") or 0),
                "avg_cost": _safe_round(row.get("avg_cost")) or 0,
                "market_value": _safe_round(row.get("market_value"), 0),
                "pnl_dollar": _safe_round(row.get("pnl_dollar"), 0),
                "pnl_pct": _safe_round(row.get("pnl_pct")),
                "quant_score": _safe_round(row.get("quant_score"), 1),
                "target_price": target_f,
                "upside_pct": _upside(price_f, target_f),
            })

        # Watchlist enriched table (scores only, no P&L)
        enriched_watchlist = []
        for _, row in df_watchlist.iterrows():
            price_f = _safe_round(row.get("current_price"))
            target_f = _safe_round(row.get("target_price"))
            enriched_watchlist.append({
                "symbol": row["symbol"],
                "current_price": price_f,
                "quant_score": _safe_round(row.get("quant_score"), 1),
                "signal": SIGNAL_CN.get(str(row.get("signal", "")), str(row.get("signal", ""))),
                "action": str(row.get("action", "👀 观察")),
                "target_price": target_f,
                "upside_pct": _upside(price_f, target_f),
            })

        # ── KPI values (HOLDINGS ONLY) ────────────────────────────────────
        total_value = df_holdings["market_value"].dropna().sum()
        total_cost = df_holdings.loc[
            df_holdings["avg_cost"] > 0,
        ].apply(lambda r: float(r.get("shares", 0)) * float(r.get("avg_cost", 0)), axis=1).sum()
        total_pnl = df_holdings.loc[
            df_holdings["avg_cost"] > 0, "pnl_dollar"
        ].dropna().sum()
        total_return_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0.0

        # Avg score across all analysed symbols (holdings + watchlist)
        valid_scores = df["quant_score"].dropna()
        avg_quant = valid_scores.mean() if not valid_scores.empty else 50.0

        # Risk level & portfolio health
        n_alert = sum(1 for _, r in df_holdings.iterrows()
                       if str(r.get("risk_tier", "")).startswith("🔴"))
        _, risk_display = _portfolio_risk_level(avg_quant, n_alert, len(df_holdings))

        n_warnings = len(all_warnings) if 'all_warnings' in dir() else 0
        _, health_display = _portfolio_health(n_warnings, avg_quant)

        kpi_return = f"{total_return_pct:+.1f}%"
        kpi_risk = risk_display
        kpi_health = health_display

        # Market status banner
        market_banner = html.Div()  # Empty by default
        try:
            from src.data.regime import detect_market_regime
            regime = detect_market_regime()
            if regime:
                regime_text = getattr(regime, 'summary_zh', lambda: str(regime))()
                vix_val = getattr(regime, 'vix_level', None)
                vix_str = f"  |  VIX: {vix_val:.1f}" if vix_val else ""
                banner_color = "success" if "bull" in str(getattr(regime, 'regime', '')) else (
                    "danger" if "bear" in str(getattr(regime, 'regime', '')) else "warning"
                )
                market_banner = dbc.Alert(
                    f"📈 市场状态: {regime_text}{vix_str}",
                    color=banner_color,
                    dismissable=True,
                    style={
                        "fontSize": "12px",
                        "fontFamily": "JetBrains Mono, monospace",
                        "marginBottom": "8px",
                    },
                )
        except Exception:
            pass

        return (
            df.to_json(orient="records"),
            enriched_holdings,
            enriched_watchlist,
            alloc_fig,
            pnl_fig,
            scorecard_fig,
            corr_fig,
            conc_fig,
            stress_fig,
            overlap_fig,
            warnings_div,
            opp_fig,
            kpi_return,
            kpi_risk,
            kpi_health,
            html.Span(
                f"✅ 数据已更新  |  最后刷新: {_dt.now().strftime('%H:%M:%S')}  |  "
                f"持仓{len(df_holdings)}只 · 观察{len(df_watchlist)}只",
                style={"color": GREEN, "fontSize": "11px"},
            ),
            market_banner,
        )

    # Callback 5: Trigger universe scan (runs in background thread)
    @app.callback(
        Output("scan-status", "children"),
        Output("opportunities-chart", "figure", allow_duplicate=True),
        Input("scan-universe-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def trigger_universe_scan(n_clicks):
        if not n_clicks:
            return "", go.Figure(layout=_layout(height=200))

        import subprocess
        import threading
        import json
        from datetime import datetime, timezone

        scan_script = Path(__file__).parent / "scripts" / "universe_scan.py"

        # Check if a scan is already running
        _lock_file = Path(__file__).parent / "data" / "cache" / ".scan_running"
        if _lock_file.exists():
            try:
                started = datetime.fromisoformat(_lock_file.read_text().strip())
                age_min = (datetime.now(timezone.utc) - started).total_seconds() / 60
                if age_min < 30:
                    return (
                        html.Span(
                            f"⏳ 扫描进行中 (已运行{age_min:.0f}分钟)...",
                            style={"color": GOLD},
                        ),
                        go.Figure(layout=_layout(
                            title="Top Opportunities (scanning...)", height=200,
                        )),
                    )
            except Exception:
                pass
            _lock_file.unlink(missing_ok=True)

        # Launch scan in background thread
        def _run_scan():
            _lock_file.parent.mkdir(parents=True, exist_ok=True)
            _lock_file.write_text(datetime.now(timezone.utc).isoformat())
            try:
                subprocess.run(
                    [sys.executable, str(scan_script), "--top-n", "30"],
                    cwd=str(Path(__file__).parent),
                    capture_output=True,
                    timeout=1200,  # 20 min max
                )
            except Exception as exc:
                logger.warning("Universe scan failed: %s", exc)
            finally:
                _lock_file.unlink(missing_ok=True)

        thread = threading.Thread(target=_run_scan, daemon=True)
        thread.start()

        # Return immediate feedback — results appear on next Refresh Prices
        return (
            html.Span([
                html.Span("🚀 扫描已启动 — ", style={"color": GREEN}),
                html.Span(
                    "正在后台评分约500只标普500成份股 (约10-15分钟)。"
                    "完成后刷新页面即可查看结果。",
                    style={"color": TEXT},
                ),
            ]),
            go.Figure(layout=_layout(
                title="Top Opportunities (scan in progress...)", height=200,
            )),
        )

    # ── AI Analysis: background thread + file-based result passing ──────────
    _AI_RESULT_DIR = Path(__file__).parent / "data" / "cache"

    def _render_ai_result(rec: dict) -> html.Div:
        """Build the Dash component tree for a completed AI analysis."""
        signal_color = {
            "STRONG_BUY": GREEN, "BUY": BLUE,
            "HOLD": GOLD, "SELL": RED, "STRONG_SELL": "#8b0000",
        }.get(rec.get("signal", ""), TEXT)
        symbol = rec.get("symbol", "?")
        conf = rec.get("confidence", 0)
        target = rec.get("price_target")
        qs = rec.get("quant_score")

        cards: list = [dbc.Row([
            dbc.Col(html.Div([
                html.H4(
                    f"{symbol} — {rec.get('signal', '?')}",
                    style={"color": signal_color, "fontWeight": 700, "margin": 0},
                ),
                html.Span(
                    f"置信度: {conf:.0%}"
                    + (f"  |  目标价: ${target:,.2f}" if target else "")
                    + (f"  |  量化评分: {qs:.1f}/100" if qs else ""),
                    style={"fontSize": "13px", "color": TEXT},
                ),
            ]), width=12),
        ], className="mb-3")]

        sections = [
            ("技术面分析", rec.get("technical_summary")),
            ("基本面分析", rec.get("fundamental_summary")),
            ("市场情绪", rec.get("sentiment_summary")),
            ("量化评分", rec.get("quant_summary")),
            ("行业对比", rec.get("sector_summary")),
            ("多空辩论", rec.get("debate_summary")),
            ("信号动态", rec.get("signal_dynamics_summary")),
            ("跨资产背景", rec.get("cross_asset_summary")),
            ("事件风险", rec.get("event_risk_summary")),
            ("投资大师视角", rec.get("philosophy_summary")),
            ("风险评估", (
                f"风险等级: {rec.get('risk_level')} | "
                f"最大仓位: {rec.get('max_position_pct', 5):.0f}% | "
                f"止损位: {rec.get('stop_loss_pct', 8):.1f}%"
            )),
        ]
        catalysts = rec.get("catalysts", [])
        if catalysts:
            sections.append(("关键催化剂", "\n".join(f"• {c}" for c in catalysts)))

        for title, content in sections:
            if not content:
                continue
            cards.append(dbc.Card(
                dbc.CardBody([
                    html.H6(title, style={"color": GOLD, "fontWeight": 600, "fontSize": "12px"}),
                    html.P(content, style={
                        "fontSize": "12px", "color": TEXT, "whiteSpace": "pre-wrap",
                        "margin": 0, "lineHeight": "1.6",
                    }),
                ]),
                style={
                    "backgroundColor": "#12171e",
                    "border": f"1px solid {BORDER}",
                    "borderRadius": "6px",
                    "marginBottom": "8px",
                },
            ))
        return html.Div(cards)

    # Callback 6a: Launch AI analysis → start background thread + enable polling
    @app.callback(
        Output("ai-analysis-output", "children"),
        Output("ai-poll-interval", "max_intervals"),
        Output("ai-poll-symbol", "data"),
        Input("ai-analysis-btn", "n_clicks"),
        State("ai-analysis-select", "value"),
        State("ai-analysis-symbol", "value"),
        prevent_initial_call=True,
    )
    def launch_ai_analysis(n_clicks, select_value, text_input):
        if not n_clicks:
            raise dash.exceptions.PreventUpdate

        # Prefer text input if provided, otherwise use dropdown
        symbol_input = (text_input or "").strip().upper() or (select_value or "").strip().upper()
        symbol = symbol_input
        if not symbol:
            return (
                dbc.Alert("请输入股票代码", color="warning", style={"fontSize": "12px"}),
                0, "",
            )

        import os
        import json
        import threading

        has_ark = bool(os.environ.get("ARK_API_KEY"))
        has_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))
        if not has_ark and not has_claude:
            return (
                dbc.Alert([
                    html.Strong("需要LLM API密钥。"),
                    html.Span("请在.env文件中设置 ARK_API_KEY 或 ANTHROPIC_API_KEY"),
                ], color="danger", style={"fontSize": "12px"}),
                0, "",
            )

        result_file = _AI_RESULT_DIR / f"ai_analysis_{symbol}.json"
        status_file = _AI_RESULT_DIR / f"ai_analysis_{symbol}.status"
        result_file.unlink(missing_ok=True)
        _AI_RESULT_DIR.mkdir(parents=True, exist_ok=True)
        status_file.write_text("running")

        def _run():
            try:
                from src.config import load_and_validate_config
                from src.pipeline import AnalysisPipeline

                cfg_path = Path(__file__).parent / "config" / "settings.yaml"
                config = load_and_validate_config(str(cfg_path))
                pipeline = AnalysisPipeline(config)
                rec = pipeline.analyze_stock(symbol, symbol)

                sig = rec.signal.value if hasattr(rec.signal, "value") else str(rec.signal)
                risk = rec.risk_assessment
                output = {
                    "symbol": symbol, "signal": sig,
                    "confidence": rec.confidence, "price_target": rec.price_target,
                    "quant_score": rec.quant_score,
                    "technical_summary": rec.technical_summary,
                    "fundamental_summary": rec.fundamental_summary,
                    "sentiment_summary": rec.sentiment_summary,
                    "quant_summary": rec.quant_summary,
                    "sector_summary": rec.sector_summary,
                    "debate_summary": rec.debate_summary,
                    "signal_dynamics_summary": rec.signal_dynamics_summary,
                    "cross_asset_summary": rec.cross_asset_summary,
                    "event_risk_summary": rec.event_risk_summary,
                    "philosophy_summary": rec.philosophy_summary,
                    "risk_level": getattr(risk, "risk_level", "MEDIUM"),
                    "max_position_pct": getattr(risk, "max_position_pct", 5),
                    "stop_loss_pct": getattr(risk, "stop_loss_pct", 8),
                    "catalysts": rec.catalysts or [],
                }
                result_file.write_text(json.dumps(output, default=str))
                status_file.write_text("done")
            except Exception as exc:
                logger.error("AI analysis thread failed: %s", exc)
                status_file.write_text(f"error: {exc}")

        threading.Thread(target=_run, daemon=True).start()

        return (
            html.Span(
                f"🤖 正在分析 {symbol} — 多智能体AI流水线运行中 (~60-90秒)...",
                style={"color": GOLD, "fontSize": "12px"},
            ),
            120,  # enable polling (max 120 intervals × 3s = 6 min)
            symbol,
        )

    # Callback 6b: Poll for AI results every 3s
    @app.callback(
        Output("ai-analysis-output", "children", allow_duplicate=True),
        Output("ai-poll-interval", "max_intervals", allow_duplicate=True),
        Input("ai-poll-interval", "n_intervals"),
        State("ai-poll-symbol", "data"),
        prevent_initial_call=True,
    )
    def poll_ai_results(n_intervals, symbol):
        import json

        if not symbol or not n_intervals:
            raise dash.exceptions.PreventUpdate

        status_file = _AI_RESULT_DIR / f"ai_analysis_{symbol}.status"
        result_file = _AI_RESULT_DIR / f"ai_analysis_{symbol}.json"

        if not status_file.exists():
            raise dash.exceptions.PreventUpdate

        status = status_file.read_text().strip()

        if status == "running":
            return (
                html.Span(
                    f"🤖 正在分析 {symbol} — AI智能体工作中 (已运行{n_intervals * 3}秒)...",
                    style={"color": GOLD, "fontSize": "12px"},
                ),
                120,  # keep polling
            )

        if status.startswith("error"):
            return (
                dbc.Alert(f"Analysis failed: {status}", color="danger",
                          style={"fontSize": "12px"}),
                0,  # stop polling
            )

        # Done
        try:
            data = json.loads(result_file.read_text())

            # Portfolio batch result
            if "stocks" in data:
                cards = [html.H5(
                    f"📋 全持仓AI分析 ({len(data['stocks'])}只)",
                    style={"color": GOLD, "fontWeight": 700, "marginBottom": "12px"},
                )]
                for stock in data["stocks"]:
                    if stock.get("signal") == "ERROR":
                        cards.append(dbc.Alert(
                            f"{stock['symbol']}: 分析失败 — {stock.get('error', '未知错误')}",
                            color="danger", style={"fontSize": "12px"},
                        ))
                        continue
                    cards.append(_render_ai_result(stock))
                    cards.append(html.Hr(style={"borderColor": BORDER, "margin": "16px 0"}))
                return html.Div(cards), 0

            # Single stock result
            return _render_ai_result(data), 0
        except Exception as exc:
            return (
                dbc.Alert(f"Parse error: {exc}", color="danger"),
                0,
            )

    # Callback 7: One-click portfolio AI analysis (all holdings)
    @app.callback(
        Output("ai-analysis-output", "children", allow_duplicate=True),
        Output("ai-poll-interval", "max_intervals", allow_duplicate=True),
        Output("ai-poll-symbol", "data", allow_duplicate=True),
        Input("ai-portfolio-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def launch_portfolio_ai(n_clicks):
        if not n_clicks:
            raise dash.exceptions.PreventUpdate

        import os
        import json
        import threading

        has_ark = bool(os.environ.get("ARK_API_KEY"))
        has_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))
        if not has_ark and not has_claude:
            return (
                dbc.Alert([
                    html.Strong("需要LLM API密钥。"),
                    html.Span("请在.env文件中设置 ARK_API_KEY 或 ANTHROPIC_API_KEY"),
                ], color="danger", style={"fontSize": "12px"}),
                0, "",
            )

        # Use "PORTFOLIO" as the special symbol key
        result_file = _AI_RESULT_DIR / "ai_analysis_PORTFOLIO.json"
        status_file = _AI_RESULT_DIR / "ai_analysis_PORTFOLIO.status"
        result_file.unlink(missing_ok=True)
        _AI_RESULT_DIR.mkdir(parents=True, exist_ok=True)
        status_file.write_text("running")

        holding_symbols = list(USER_HOLDINGS.keys())

        def _run():
            try:
                from src.config import load_and_validate_config
                from src.pipeline import AnalysisPipeline

                cfg_path = Path(__file__).parent / "config" / "settings.yaml"
                config = load_and_validate_config(str(cfg_path))
                pipeline = AnalysisPipeline(config)

                results = []
                for sym in holding_symbols:
                    try:
                        rec = pipeline.analyze_stock(sym, sym)
                        sig = rec.signal.value if hasattr(rec.signal, "value") else str(rec.signal)
                        risk = rec.risk_assessment
                        results.append({
                            "symbol": sym,
                            "signal": sig,
                            "confidence": rec.confidence,
                            "price_target": rec.price_target,
                            "quant_score": rec.quant_score,
                            "technical_summary": rec.technical_summary,
                            "fundamental_summary": rec.fundamental_summary,
                            "sentiment_summary": rec.sentiment_summary,
                            "risk_level": getattr(risk, "risk_level", "MEDIUM"),
                            "catalysts": rec.catalysts or [],
                        })
                    except Exception as exc:
                        logger.warning("Portfolio AI: %s failed: %s", sym, exc)
                        results.append({"symbol": sym, "signal": "ERROR", "error": str(exc)})

                result_file.write_text(json.dumps({"stocks": results}, default=str))
                status_file.write_text("done")
            except Exception as exc:
                logger.error("Portfolio AI failed: %s", exc)
                status_file.write_text(f"error: {exc}")

        threading.Thread(target=_run, daemon=True).start()

        return (
            html.Span(
                f"🤖 正在分析全部{len(holding_symbols)}只持仓 — "
                f"{'、'.join(holding_symbols)} (~{len(holding_symbols)*60}秒)...",
                style={"color": GOLD, "fontSize": "12px"},
            ),
            120,
            "PORTFOLIO",
        )
