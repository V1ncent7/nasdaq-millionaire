"""Portfolio composition analysis — correlation, concentration, and overlap.

Provides portfolio-level metrics that the per-stock analysis pipeline cannot:
  - Return correlation matrix across holdings
  - Herfindahl–Hirschman concentration index
  - ETF↔stock overlap estimation
  - Sector & geographic decomposition
  - Diversification ratio (risk reduction from imperfect correlation)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Known ETF compositions (top-N weight estimates for overlap detection) ──
# Source: approximate from fund prospectus data, updated periodically
_ETF_TOP_HOLDINGS: dict[str, dict[str, float]] = {
    "VOO": {
        "AAPL": 0.072, "MSFT": 0.066, "NVDA": 0.060, "AMZN": 0.037,
        "META": 0.027, "GOOGL": 0.021, "GOOG": 0.018, "BRK.B": 0.017,
        "AVGO": 0.017, "TSLA": 0.015, "JPM": 0.014, "LLY": 0.014,
    },
    "QQQ": {
        "AAPL": 0.090, "MSFT": 0.082, "NVDA": 0.078, "AMZN": 0.053,
        "META": 0.048, "AVGO": 0.043, "GOOGL": 0.031, "GOOG": 0.027,
        "COST": 0.027, "TSLA": 0.025, "NFLX": 0.022, "LIN": 0.018,
    },
    "SPY": {
        "AAPL": 0.072, "MSFT": 0.066, "NVDA": 0.060, "AMZN": 0.037,
        "META": 0.027, "GOOGL": 0.021, "GOOG": 0.018, "BRK.B": 0.017,
        "AVGO": 0.017, "TSLA": 0.015,
    },
    "KWEB": {
        "BABA": 0.095, "PDD": 0.090, "MEITUAN": 0.080, "JD": 0.075,
        "BIDU": 0.055, "NTES": 0.050, "TCOM": 0.045, "BILI": 0.035,
    },
}

# Sector classification for common holdings
_SECTOR_MAP: dict[str, str] = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Communication Services", "GOOG": "Communication Services",
    "AMZN": "Consumer Discretionary", "META": "Communication Services",
    "TSLA": "Consumer Discretionary", "AVGO": "Technology",
    "NOW": "Technology", "V": "Financials", "LLY": "Healthcare",
    "COST": "Consumer Staples", "CRWD": "Technology",
    "VOO": "US Broad Market ETF", "QQQ": "US Tech ETF",
    "SPY": "US Broad Market ETF", "KWEB": "China Internet ETF",
}

# Geographic classification
_GEO_MAP: dict[str, str] = {
    "VOO": "US Broad", "SPY": "US Broad", "QQQ": "US Tech",
    "KWEB": "China", "AAPL": "US", "MSFT": "US", "NVDA": "US",
    "GOOGL": "US", "AMZN": "US", "META": "US", "TSLA": "US",
    "AVGO": "US", "NOW": "US", "V": "US", "LLY": "US",
    "COST": "US", "CRWD": "US",
}


@dataclass(frozen=True)
class OverlapPair:
    """Overlap between two holdings via shared underlying stocks."""
    symbol_a: str
    symbol_b: str
    overlap_pct: float          # Weighted overlap (0-1)
    shared_stocks: list[str]    # Stocks appearing in both


@dataclass(frozen=True)
class ConcentrationMetrics:
    """Portfolio concentration statistics."""
    hhi: float                  # Herfindahl–Hirschman Index (0-10000)
    hhi_effective_n: float      # Effective number of positions (1/HHI_norm)
    top1_pct: float             # Largest single position %
    top3_pct: float             # Top-3 combined %
    top5_pct: float
    level: str                  # "LOW", "MODERATE", "HIGH", "EXTREME"


@dataclass
class CorrelationResult:
    """Correlation analysis across holdings."""
    matrix: pd.DataFrame                    # Pairwise correlation matrix
    avg_correlation: float                  # Mean pairwise correlation
    diversification_ratio: float            # σ_weighted / σ_portfolio
    highly_correlated_pairs: list[tuple[str, str, float]]  # Pairs with corr > 0.85
    weakly_correlated_pairs: list[tuple[str, str, float]]  # Pairs with corr < 0.3


@dataclass
class CompositionAnalysis:
    """Full portfolio composition report."""
    concentration: ConcentrationMetrics
    correlation: Optional[CorrelationResult]
    overlaps: list[OverlapPair]
    sector_weights: dict[str, float]        # sector → weight %
    geo_weights: dict[str, float]           # geography → weight %
    asset_type: dict[str, float]            # "ETF" / "Stock" / "Cash" → weight %
    effective_exposures: dict[str, float]   # symbol → effective share-equivalents
    warnings: list[str]


# ── Public API ────────────────────────────────────────────────────────────────

def compute_correlation(
    symbols: list[str],
    weights: dict[str, float],
    lookback_days: int = 252,
) -> Optional[CorrelationResult]:
    """Compute return correlation matrix for holdings.

    Uses daily close prices from yfinance. Returns None on data error.
    """
    import yfinance as yf

    if len(symbols) < 2:
        return None

    try:
        data = yf.download(symbols, period=f"{lookback_days + 30}d", progress=False)
        if data.empty:
            data = yf.download(symbols, period=f"{lookback_days + 30}d")
        if data.empty:
            return None

        # Handle multi-level columns from yfinance
        if isinstance(data.columns, pd.MultiIndex):
            closes = data["Close"]
        else:
            closes = data[["Close"]].copy()
            closes.columns = symbols

        returns = closes.pct_change().dropna()
        if len(returns) < 60:
            return None

        corr = returns.corr()

        # Average pairwise correlation (off-diagonal)
        n = len(symbols)
        mask = ~np.eye(n, dtype=bool)
        avg_corr = float(corr.values[mask].mean()) if n > 1 else 0.0

        # Diversification ratio: sum(w_i * σ_i) / σ_portfolio
        vols = returns.std() * np.sqrt(252)
        w = np.array([weights.get(s, 0) for s in symbols])
        w_norm = w / w.sum() if w.sum() > 0 else w
        weighted_vol_sum = float(np.dot(w_norm, vols.values))
        cov = returns.cov() * 252
        port_var = float(w_norm @ cov.values @ w_norm)
        port_vol = np.sqrt(port_var) if port_var > 0 else 1e-6
        div_ratio = weighted_vol_sum / port_vol if port_vol > 0 else 1.0

        # Flag pairs
        high_pairs = []
        low_pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                c = float(corr.iloc[i, j])
                pair = (symbols[i], symbols[j], c)
                if c > 0.85:
                    high_pairs.append(pair)
                elif c < 0.3:
                    low_pairs.append(pair)

        return CorrelationResult(
            matrix=corr,
            avg_correlation=round(avg_corr, 3),
            diversification_ratio=round(div_ratio, 3),
            highly_correlated_pairs=high_pairs,
            weakly_correlated_pairs=low_pairs,
        )
    except Exception as exc:
        logger.warning("Correlation computation failed: %s", exc)
        return None


def compute_concentration(
    weights: dict[str, float],
) -> ConcentrationMetrics:
    """Compute Herfindahl–Hirschman Index and concentration metrics."""
    if not weights:
        return ConcentrationMetrics(
            hhi=0, hhi_effective_n=0, top1_pct=0, top3_pct=0, top5_pct=0,
            level="N/A",
        )

    sorted_w = sorted(weights.values(), reverse=True)
    total = sum(sorted_w) or 1.0
    norm_w = [w / total * 100 for w in sorted_w]

    hhi = sum(w ** 2 for w in norm_w)
    effective_n = 10000.0 / hhi if hhi > 0 else len(norm_w)

    top1 = norm_w[0] if len(norm_w) >= 1 else 0
    top3 = sum(norm_w[:3]) if len(norm_w) >= 3 else sum(norm_w)
    top5 = sum(norm_w[:5]) if len(norm_w) >= 5 else sum(norm_w)

    if hhi > 4000:
        level = "EXTREME"
    elif hhi > 2500:
        level = "HIGH"
    elif hhi > 1500:
        level = "MODERATE"
    else:
        level = "LOW"

    return ConcentrationMetrics(
        hhi=round(hhi, 1),
        hhi_effective_n=round(effective_n, 1),
        top1_pct=round(top1, 1),
        top3_pct=round(top3, 1),
        top5_pct=round(top5, 1),
        level=level,
    )


def compute_overlaps(
    holdings: dict[str, float],
) -> list[OverlapPair]:
    """Detect overlap between ETFs and individual stocks in the portfolio.

    For each ETF with known holdings, checks what portion overlaps with
    other portfolio positions (both other ETFs and individual stocks).
    """
    results: list[OverlapPair] = []
    symbols = list(holdings.keys())

    for i, sym_a in enumerate(symbols):
        comp_a = _ETF_TOP_HOLDINGS.get(sym_a)
        if comp_a is None:
            continue

        for j in range(i + 1, len(symbols)):
            sym_b = symbols[j]
            comp_b = _ETF_TOP_HOLDINGS.get(sym_b)

            if comp_b is not None:
                # ETF ↔ ETF overlap
                shared = set(comp_a.keys()) & set(comp_b.keys())
                if shared:
                    overlap = sum(
                        min(comp_a[s], comp_b[s]) for s in shared
                    )
                    results.append(OverlapPair(
                        symbol_a=sym_a, symbol_b=sym_b,
                        overlap_pct=round(overlap, 4),
                        shared_stocks=sorted(shared),
                    ))
            elif sym_b in comp_a:
                # ETF ↔ individual stock overlap
                results.append(OverlapPair(
                    symbol_a=sym_a, symbol_b=sym_b,
                    overlap_pct=round(comp_a[sym_b], 4),
                    shared_stocks=[sym_b],
                ))

    return sorted(results, key=lambda o: -o.overlap_pct)


def compute_effective_exposure(
    holdings: dict[str, float],
    prices: dict[str, float],
) -> dict[str, float]:
    """Compute effective share-equivalent exposure through ETF pass-through.

    If you hold NVDA directly AND hold QQQ which has ~7.8% NVDA,
    your effective NVDA exposure = direct shares + QQQ_shares * QQQ_price * 0.078 / NVDA_price.
    """
    # Start with direct holdings
    effective: dict[str, float] = {}
    for sym, shares in holdings.items():
        if shares > 0:
            effective[sym] = effective.get(sym, 0) + shares

    # Add indirect through ETFs
    for etf_sym, etf_shares in holdings.items():
        comp = _ETF_TOP_HOLDINGS.get(etf_sym)
        if comp is None or etf_shares <= 0:
            continue
        etf_price = prices.get(etf_sym, 0)
        if etf_price <= 0:
            continue
        etf_value = etf_shares * etf_price

        for stock, pct in comp.items():
            stock_price = prices.get(stock, 0)
            if stock_price > 0:
                indirect_shares = (etf_value * pct) / stock_price
                if stock in effective:
                    effective[stock] = effective[stock] + indirect_shares
                elif indirect_shares > 0.5:
                    effective[stock] = indirect_shares

    return {k: round(v, 2) for k, v in sorted(
        effective.items(), key=lambda x: -x[1]
    )}


def analyze_composition(
    holdings: dict[str, float],
    prices: dict[str, float],
    cash_balance: float = 0.0,
    lookback_days: int = 252,
) -> CompositionAnalysis:
    """Run full portfolio composition analysis.

    Args:
        holdings: {symbol: shares} for positions with shares > 0.
        prices: {symbol: current_price} for all holdings.
        cash_balance: Cash available in the account.
        lookback_days: Days of history for correlation.

    Returns:
        CompositionAnalysis with all metrics.
    """
    # Market values
    market_values = {
        sym: shares * prices.get(sym, 0)
        for sym, shares in holdings.items()
        if shares > 0 and prices.get(sym, 0) > 0
    }
    total_equity = sum(market_values.values())
    total_account = total_equity + cash_balance

    # Weights (equity-relative)
    weights = {
        sym: mv / total_equity if total_equity > 0 else 0
        for sym, mv in market_values.items()
    }

    # Asset type decomposition
    etf_value = sum(mv for sym, mv in market_values.items() if sym in _ETF_TOP_HOLDINGS)
    stock_value = total_equity - etf_value
    asset_type = {
        "ETF": round(etf_value / total_account * 100, 1) if total_account > 0 else 0,
        "Stock": round(stock_value / total_account * 100, 1) if total_account > 0 else 0,
        "Cash": round(cash_balance / total_account * 100, 1) if total_account > 0 else 0,
    }

    # Sector decomposition
    sector_weights: dict[str, float] = {}
    for sym, w in weights.items():
        sector = _SECTOR_MAP.get(sym, "Other")
        sector_weights[sector] = sector_weights.get(sector, 0) + w * 100

    # Geographic decomposition
    geo_weights: dict[str, float] = {}
    for sym, w in weights.items():
        geo = _GEO_MAP.get(sym, "Other")
        geo_weights[geo] = geo_weights.get(geo, 0) + w * 100

    # Concentration
    concentration = compute_concentration(market_values)

    # Correlation
    active_symbols = [s for s in holdings if holdings[s] > 0]
    correlation = compute_correlation(active_symbols, weights, lookback_days)

    # Overlaps
    overlaps = compute_overlaps(holdings)

    # Effective exposure
    effective_exposures = compute_effective_exposure(holdings, prices)

    # Build warnings
    warnings: list[str] = []

    if concentration.hhi > 2500:
        warnings.append(
            f"HIGH concentration: HHI={concentration.hhi:.0f} "
            f"(effective {concentration.hhi_effective_n:.1f} positions)"
        )

    if correlation and correlation.highly_correlated_pairs:
        for a, b, c in correlation.highly_correlated_pairs:
            warnings.append(
                f"{a}↔{b} correlation = {c:.2f} — "
                f"minimal diversification benefit from holding both"
            )

    for ov in overlaps:
        if ov.overlap_pct > 0.15:
            warnings.append(
                f"{ov.symbol_a}↔{ov.symbol_b} overlap = {ov.overlap_pct:.1%} "
                f"via {', '.join(ov.shared_stocks[:5])}"
            )

    if asset_type.get("Cash", 0) > 40:
        warnings.append(
            f"Cash = {asset_type['Cash']:.0f}% of account — "
            f"consider deploying gradually (DCA)"
        )

    # Check tech over-concentration (direct + indirect)
    tech_direct = sum(
        w for sym, w in weights.items()
        if _SECTOR_MAP.get(sym, "") in ("Technology", "US Tech ETF")
    ) * 100
    if tech_direct > 50:
        warnings.append(
            f"Technology exposure = {tech_direct:.0f}% — "
            f"consider adding defensive sectors"
        )

    return CompositionAnalysis(
        concentration=concentration,
        correlation=correlation,
        overlaps=overlaps,
        sector_weights=dict(sorted(sector_weights.items(), key=lambda x: -x[1])),
        geo_weights=dict(sorted(geo_weights.items(), key=lambda x: -x[1])),
        asset_type=asset_type,
        effective_exposures=effective_exposures,
        warnings=warnings,
    )
