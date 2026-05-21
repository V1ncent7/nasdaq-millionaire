"""Alpha158-inspired feature engineering for ML-based stock scoring.

Computes ~70 features from OHLCV data, inspired by Microsoft Qlib's Alpha158
factor library. No qlib dependency required — pure pandas/numpy.

Feature groups:
  KBAR  (5)  — candlestick shape features
  ROC   (5)  — rate-of-change over [5,10,20,30,60] day windows
  MA    (5)  — price / MA ratio over [5,10,20,30,60] day windows
  STD   (5)  — rolling return std over [5,10,20,30,60] day windows
  BETA  (5)  — price regression slope over [5,10,20,30,60] day windows
  RSQR  (5)  — R² of price regression over [5,10,20,30,60] day windows
  MAX   (5)  — max(close over N) / close - 1
  MIN   (5)  — min(close over N) / close - 1
  RSV   (5)  — relative strength value (where price sits in N-day range)
  RANK  (5)  — percentile rank of today's close in N-day window
  VSTD  (4)  — rolling std of volume over [5,10,20,30] day windows
  VMA   (4)  — volume / MA(volume) ratio over [5,10,20,30] day windows
  TECH  (9)  — RSI, MACD, BB, ATR, OBV, MFI, Stoch %%K
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import ta as ta_lib

logger = logging.getLogger(__name__)

WINDOWS = [5, 10, 20, 30, 60]
VOL_WINDOWS = [5, 10, 20, 30]

FEATURE_NAMES: list[str] = []
for _w in WINDOWS:
    for _grp in ["ROC", "MA", "STD", "BETA", "RSQR", "MAX", "MIN", "RSV", "RANK"]:
        FEATURE_NAMES.append(f"{_grp}_{_w}")
for _w in VOL_WINDOWS:
    FEATURE_NAMES.append(f"VSTD_{_w}")
    FEATURE_NAMES.append(f"VMA_{_w}")
for _k in ["KMID", "KLEN", "KUP", "KLOW", "KSFT"]:
    FEATURE_NAMES.append(_k)
for _t in ["RSI14", "MACD_HIST", "BB_POS", "BB_WIDTH", "ATR_PCT", "OBV_TREND", "MFI14", "STOCH_K", "PRICE_52W",
           "ROC_120", "MOM_12_1"]:
    FEATURE_NAMES.append(_t)

# Market regime context features (computed from SPY; default 0.0 when SPY unavailable)
MKT_FEATURE_NAMES = ["MKT_ROC_20", "MKT_ROC_60", "MKT_ABOVE_200MA", "MKT_VOL_20"]
for _m in MKT_FEATURE_NAMES:
    FEATURE_NAMES.append(_m)

# Fundamental quality/value features (default 0.0 when quarterly data unavailable)
# Built from quarterly income stmt + balance sheet + cash flow via build_fund_daily().
FUND_FEATURE_NAMES = [
    "FUND_GROSS_MARGIN",  # gross_profit_ttm / revenue_ttm
    "FUND_NET_MARGIN",    # net_income_ttm / revenue_ttm
    "FUND_ROE",           # net_income_ttm / avg_equity
    "FUND_DE",            # total_debt / total_equity (leverage)
    "FUND_REV_GROWTH",    # revenue_ttm / revenue_ttm_1y_ago - 1
    "FUND_FCF_MARGIN",    # (operating_cf + capex) / revenue_ttm
]
for _f in FUND_FEATURE_NAMES:
    FEATURE_NAMES.append(_f)

# ── Enrichment features (macro, VIX, options, analyst) ─────────────────────
# These are populated from external fetchers when available; default 0.0.
MACRO_FEATURE_NAMES = [
    "MACRO_VIX",             # VIX raw level / 30 (normalised ~0-2)
    "MACRO_VIX_CHANGE_5D",   # 5-day VIX change (spike = fear)
    "MACRO_YIELD_10Y",       # 10Y yield normalised (/ 5.0)
    "MACRO_FED_RATE",        # Fed funds rate normalised (/ 5.0)
    "MACRO_CPI_YOY",         # CPI YoY % / 5.0
]
for _ma in MACRO_FEATURE_NAMES:
    FEATURE_NAMES.append(_ma)

OPTIONS_FEATURE_NAMES = [
    "OPT_PC_RATIO_OI",      # P/C by open interest (1.0 = balanced, >1.5 bearish)
    "OPT_PC_RATIO_VOL",     # P/C by volume
    "OPT_IV_PERCENTILE",    # IV vs 30d HV proxy (>1 = elevated)
    "OPT_MAX_PAIN_DIST",    # (max_pain - price) / price (positive = above, negative = below)
]
for _op in OPTIONS_FEATURE_NAMES:
    FEATURE_NAMES.append(_op)

ANALYST_FEATURE_NAMES = [
    "ANLST_BEAT_RATE",       # % quarters beating EPS / 100 (0-1)
    "ANLST_AVG_SURPRISE",    # Average EPS surprise % / 100
    "ANLST_NET_UPGRADES",    # net upgrades 90d (sign only: -1, 0, +1)
    "ANLST_CONSENSUS",       # weighted recommendation score (0-1; 0=sell, 1=buy)
]
for _an in ANALYST_FEATURE_NAMES:
    FEATURE_NAMES.append(_an)

# Interaction / cross-feature terms (computed from base features above)
INTERACTION_FEATURE_NAMES = [
    "IX_RSI_x_ATR",          # RSI normalised × ATR% (volatility-adjusted momentum)
    "IX_MOM_x_VOL",          # MOM_12_1 × STD_60 (momentum quality)
    "IX_MKT_x_BETA",         # MKT_ROC_60 × BETA_60 (market-sensitive trend)
    "IX_VALUE_x_GROWTH",     # FUND_NET_MARGIN × FUND_REV_GROWTH (quality × growth)
    "IX_FLOW_x_MOM",         # VMA_5 × ROC_20 (volume-confirmed momentum)
]
for _ix in INTERACTION_FEATURE_NAMES:
    FEATURE_NAMES.append(_ix)

# All enrichment feature names combined (for easy defaulting)
ENRICHMENT_FEATURE_NAMES = MACRO_FEATURE_NAMES + OPTIONS_FEATURE_NAMES + ANALYST_FEATURE_NAMES + INTERACTION_FEATURE_NAMES

# ── Earnings proximity & post-earnings drift (OHLCV-derived) ─────────────────
EARNINGS_FEATURE_NAMES = [
    "EARN_JUMP_PROXY",       # largest |1d return| in last 60 bars (earnings proxy)
    "EARN_POST_DRIFT_5D",    # 5d return following that largest jump (post-earnings drift)
    "EARN_RECENT_GAP",       # biggest overnight gap (open/prev_close-1) in last 20 bars
]
for _e in EARNINGS_FEATURE_NAMES:
    FEATURE_NAMES.append(_e)

# ── Short-term reversal features (OHLCV-derived) ──────────────────────────────
REVERSAL_FEATURE_NAMES = [
    "REV_INTRADAY_ZSCORE",   # today's (H-L)/C z-scored vs 20d window (outlier day detector)
    "REV_OVERNIGHT_GAP_5D",  # mean overnight gap over last 5 days (gap-fade signal)
    "REV_VOL_PRICE_DIV",     # sign(OBV_slope) × -sign(price_slope) over 5d (divergence)
]
for _r in REVERSAL_FEATURE_NAMES:
    FEATURE_NAMES.append(_r)

# ── Momentum quality & regime awareness features ─────────────────────────────
QUALITY_FEATURE_NAMES = [
    "MOM_QUALITY",           # sign(ROC_20) * sign(VMA_5 - 1) — volume-confirmed momentum
    "MOM_ACCEL",             # ROC_5 - ROC_20 — short-term acceleration vs medium-term trend
    "DRAWDOWN_POS",          # (close - 52w_high) / 52w_high — how far off peak (0=at high, -0.5=50% off)
    "VOLATILITY_REGIME",     # STD_5 / STD_60 — if >1.5, short-term vol spike (regime change signal)
]
for _q in QUALITY_FEATURE_NAMES:
    FEATURE_NAMES.append(_q)

# ── Cross-sectional rank features (populated during training; 0.5 at inference) ─
XSEC_FEATURE_NAMES = [
    "PEER_MOM_RANK",         # ROC_20 percentile within sector/date (0-1)
    "PEER_VALUE_RANK",       # FUND_NET_MARGIN percentile within sector/date (0-1)
    "PEER_VOL_RANK",         # STD_20 percentile within sector/date (0-1, low=stable)
]
for _x in XSEC_FEATURE_NAMES:
    FEATURE_NAMES.append(_x)

# ── V6: Residual alpha & distributional features ─────────────────────────────
RESIDUAL_ALPHA_FEATURE_NAMES = [
    "IX_RESIDUAL_ALPHA_20",  # ROC_20 - (BETA_20 × MKT_ROC_20) — beta-adjusted 20d return
    "IX_RESIDUAL_ALPHA_60",  # ROC_60 - (BETA_60 × MKT_ROC_60) — beta-adjusted 60d return
    "IX_ALPHA_CONSISTENCY",  # 1 if sign(residual_20) == sign(residual_60), else 0
    "SKEW_20",               # skewness of 20d daily returns (positive = right tail)
    "KURT_20",               # kurtosis of 20d daily returns (high = fat tails / gap risk)
]
for _ra in RESIDUAL_ALPHA_FEATURE_NAMES:
    FEATURE_NAMES.append(_ra)

TOTAL_FEATURES = len(FEATURE_NAMES)


def compute_alpha_features(df: pd.DataFrame, min_bars: int = 120) -> Optional[pd.Series]:
    """Compute Alpha158-inspired features for the most recent bar.

    Args:
        df: OHLCV DataFrame with columns Open, High, Low, Close, Volume.
            Must have at least `min_bars` rows.
        min_bars: Minimum required bars. Returns None if insufficient history.

    Returns:
        pd.Series of ~72 features indexed by name, or None if data insufficient.
    """
    if df is None or len(df) < min_bars:
        return None

    df = df.copy()
    # Flatten MultiIndex columns (yfinance returns ('Close', 'AAPL') tuples)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    # Ensure consistent column naming
    df.columns = [str(c).strip().title() for c in df.columns]
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col not in df.columns:
            logger.warning(f"alpha_features: missing column {col}")
            return None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    open_ = df["Open"].astype(float)
    volume = df["Volume"].astype(float)

    features: dict[str, float] = {}

    # Daily returns for rolling stats
    returns = close.pct_change().fillna(0)

    # ── Price window features ──────────────────────────────────────────────
    for w in WINDOWS:
        try:
            # ROC: rate of change
            roc = close.iloc[-1] / close.iloc[-1 - w] - 1 if len(close) > w else 0.0
            features[f"ROC_{w}"] = float(roc)

            # MA: price / moving average - 1
            ma = close.rolling(w).mean().iloc[-1]
            features[f"MA_{w}"] = float(close.iloc[-1] / ma - 1) if ma and ma > 0 else 0.0

            # STD: rolling return standard deviation
            std = returns.rolling(w).std().iloc[-1]
            features[f"STD_{w}"] = float(std) if not pd.isna(std) else 0.0

            # BETA/RSQR: linear regression of close over last w days
            y = close.tail(w).values
            x = np.arange(len(y))
            if len(y) >= 2:
                poly = np.polyfit(x, y, 1)
                features[f"BETA_{w}"] = float(poly[0] / (y.mean() or 1))
                y_pred = np.polyval(poly, x)
                ss_res = np.sum((y - y_pred) ** 2)
                ss_tot = np.sum((y - y.mean()) ** 2)
                features[f"RSQR_{w}"] = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
            else:
                features[f"BETA_{w}"] = 0.0
                features[f"RSQR_{w}"] = 0.0

            # MAX/MIN/RSV: share one rolling max/min computation
            hi_w = close.rolling(w).max().iloc[-1]
            lo_w = close.rolling(w).min().iloc[-1]
            features[f"MAX_{w}"] = float(hi_w / close.iloc[-1] - 1) if close.iloc[-1] > 0 else 0.0
            features[f"MIN_{w}"] = float(lo_w / close.iloc[-1] - 1) if close.iloc[-1] > 0 else 0.0
            rng = hi_w - lo_w
            features[f"RSV_{w}"] = float((close.iloc[-1] - lo_w) / rng) if rng > 0 else 0.5

            # RANK: percentile rank of today's close in N-day window
            window_vals = close.tail(w).values
            n_below = np.sum(window_vals <= close.iloc[-1])
            features[f"RANK_{w}"] = float(n_below / len(window_vals))

        except Exception as e:
            logger.debug(f"window={w} feature error: {e}")
            for grp in ["ROC", "MA", "STD", "BETA", "RSQR", "MAX", "MIN", "RSV", "RANK"]:
                features.setdefault(f"{grp}_{w}", 0.0)

    # ── Volume window features ─────────────────────────────────────────────
    for w in VOL_WINDOWS:
        try:
            vstd = volume.rolling(w).std().iloc[-1]
            vmean = volume.rolling(w).mean().iloc[-1]
            features[f"VSTD_{w}"] = float(vstd / (vmean or 1)) if not pd.isna(vstd) else 0.0

            vma = volume.rolling(w).mean().iloc[-1]
            features[f"VMA_{w}"] = float(volume.iloc[-1] / vma) if vma and vma > 0 else 1.0
        except Exception:
            features[f"VSTD_{w}"] = 0.0
            features[f"VMA_{w}"] = 1.0

    # ── KBAR (candlestick shape) features ─────────────────────────────────
    try:
        o = float(open_.iloc[-1]) or 1.0
        c = float(close.iloc[-1])
        h = float(high.iloc[-1])
        lo = float(low.iloc[-1])
        features["KMID"] = (c - o) / o                               # Body direction
        features["KLEN"] = (h - lo) / o                              # Total range
        features["KUP"] = (h - max(o, c)) / o                        # Upper shadow
        features["KLOW"] = (min(o, c) - lo) / o                      # Lower shadow
        features["KSFT"] = (2 * c - h - lo) / o                      # Close position in range
    except Exception:
        for k in ["KMID", "KLEN", "KUP", "KLOW", "KSFT"]:
            features[k] = 0.0

    # ── Technical indicator features ──────────────────────────────────────
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rsi_vals = ta_lib.momentum.RSIIndicator(close, window=14).rsi()
            features["RSI14"] = float((rsi_vals.iloc[-1] - 50) / 50)  # normalise to -1..+1

            # MACD histogram (normalised by price)
            macd_ind = ta_lib.trend.MACD(close)
            hist_val = macd_ind.macd_diff().iloc[-1]
            features["MACD_HIST"] = float(hist_val / (close.iloc[-1] or 1))

            # Bollinger position and width
            bb = ta_lib.volatility.BollingerBands(close)
            bb_up = bb.bollinger_hband().iloc[-1]
            bb_lo = bb.bollinger_lband().iloc[-1]
            bb_mid = bb.bollinger_mavg().iloc[-1]
            bb_rng = bb_up - bb_lo
            features["BB_POS"] = float((close.iloc[-1] - bb_lo) / bb_rng) if bb_rng > 0 else 0.5
            features["BB_WIDTH"] = float(bb_rng / (bb_mid or 1))

            # ATR % of price
            atr = ta_lib.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()
            features["ATR_PCT"] = float(atr.iloc[-1] / (close.iloc[-1] or 1))

            # OBV trend (encoded: rising=1, flat=0, falling=-1)
            obv = ta_lib.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
            obv_tail = obv.tail(10)
            if len(obv_tail) >= 4:
                mid = len(obv_tail) // 2
                obv_dir = float(np.sign(obv_tail.iloc[mid:].mean() - obv_tail.iloc[:mid].mean()))
            else:
                obv_dir = 0.0
            features["OBV_TREND"] = obv_dir

            # MFI(14) normalised
            mfi = ta_lib.volume.MFIIndicator(high, low, close, volume, window=14).money_flow_index()
            features["MFI14"] = float((mfi.iloc[-1] - 50) / 50)

            # Stochastic RSI %K normalised
            stoch = ta_lib.momentum.StochRSIIndicator(close, window=14, smooth1=3, smooth2=3)
            stoch_k = stoch.stochrsi_k().iloc[-1]
            features["STOCH_K"] = float((stoch_k * 100 - 50) / 50) if not pd.isna(stoch_k) else 0.0

    except Exception as e:
        logger.debug(f"Technical features error: {e}")
        for k in ["RSI14", "MACD_HIST", "BB_POS", "BB_WIDTH", "ATR_PCT", "OBV_TREND", "MFI14", "STOCH_K"]:
            features.setdefault(k, 0.0)

    # 52-week position
    try:
        hi_52 = high.tail(252).max()
        lo_52 = low.tail(252).min()
        rng_52 = hi_52 - lo_52
        features["PRICE_52W"] = float((close.iloc[-1] - lo_52) / rng_52) if rng_52 > 0 else 0.5
    except Exception:
        features["PRICE_52W"] = 0.5

    # 6-month rate of change
    try:
        features["ROC_120"] = float(close.iloc[-1] / close.iloc[-121] - 1) if len(close) > 120 else 0.0
    except Exception:
        features["ROC_120"] = 0.0

    # 12-1 month momentum (Jegadeesh-Titman): return from -252 to -21 bars ago,
    # skipping the last month to avoid short-term reversal contamination.
    try:
        if len(close) > 252:
            features["MOM_12_1"] = float(close.iloc[-22] / close.iloc[-253] - 1)
        else:
            features["MOM_12_1"] = 0.0
    except Exception:
        features["MOM_12_1"] = 0.0

    # ── Earnings proximity & post-earnings drift (OHLCV proxy) ───────────────
    try:
        daily_rets = returns.values
        # Largest single-day absolute return in last 60 bars (earnings jump proxy)
        window_60 = daily_rets[-60:] if len(daily_rets) >= 60 else daily_rets
        jump_idx_rel = int(np.argmax(np.abs(window_60)))
        features["EARN_JUMP_PROXY"] = float(np.abs(window_60[jump_idx_rel]))

        # 5-day return following that largest jump
        jump_idx_abs = max(0, len(daily_rets) - 60) + jump_idx_rel
        if jump_idx_abs + 5 < len(close):
            post = float(close.iloc[jump_idx_abs + 5] / close.iloc[jump_idx_abs] - 1)
            features["EARN_POST_DRIFT_5D"] = float(np.clip(post, -0.5, 0.5))
        else:
            features["EARN_POST_DRIFT_5D"] = 0.0

        # Largest overnight gap in last 20 bars
        if len(open_) >= 2 and len(close) >= 2:
            gaps = (open_.values[1:] / close.values[:-1] - 1)[-20:]
            features["EARN_RECENT_GAP"] = float(gaps[np.argmax(np.abs(gaps))]) if len(gaps) > 0 else 0.0
        else:
            features["EARN_RECENT_GAP"] = 0.0
    except Exception:
        for k in EARNINGS_FEATURE_NAMES:
            features.setdefault(k, 0.0)

    # ── Short-term reversal features ─────────────────────────────────────────
    try:
        # Intraday range z-score: how extreme is today's range vs last 20 days
        ranges = ((high - low) / close).values
        if len(ranges) >= 20:
            r_20 = ranges[-20:]
            r_mean, r_std = r_20.mean(), r_20.std()
            features["REV_INTRADAY_ZSCORE"] = float((ranges[-1] - r_mean) / (r_std + 1e-8))
        else:
            features["REV_INTRADAY_ZSCORE"] = 0.0

        # Mean overnight gap over last 5 bars (gap-fade signal: large positive gap → revert)
        if len(open_) >= 6 and len(close) >= 6:
            gaps_5 = (open_.values[-5:] / close.values[-6:-1] - 1)
            features["REV_OVERNIGHT_GAP_5D"] = float(np.clip(gaps_5.mean(), -0.1, 0.1))
        else:
            features["REV_OVERNIGHT_GAP_5D"] = 0.0

        # OBV slope vs price slope divergence over 5 bars
        if len(close) >= 6 and len(volume) >= 6:
            price_slope = float(np.sign(close.iloc[-1] - close.iloc[-6]))
            obv_vals = ta_lib.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
            obv_slope = float(np.sign(obv_vals.iloc[-1] - obv_vals.iloc[-6]))
            features["REV_VOL_PRICE_DIV"] = float(obv_slope * -price_slope)  # divergence = opposite signs
        else:
            features["REV_VOL_PRICE_DIV"] = 0.0
    except Exception:
        for k in REVERSAL_FEATURE_NAMES:
            features.setdefault(k, 0.0)

    # ── Momentum quality & regime awareness features ───────────────────────────
    try:
        # Volume-confirmed momentum: sign(ROC_20) × sign(VMA_5 - 1)
        # Both price momentum and volume expansion → strong signal
        roc20 = features.get("ROC_20", 0.0)
        vma5 = features.get("VMA_5", 1.0)
        features["MOM_QUALITY"] = float(np.sign(roc20) * np.sign(vma5 - 1))

        # Momentum acceleration: short-term vs medium-term
        features["MOM_ACCEL"] = float(features.get("ROC_5", 0.0) - roc20)

        # Drawdown position from 52-week high
        hi_52 = high.tail(252).max() if len(high) >= 252 else high.max()
        features["DRAWDOWN_POS"] = float((close.iloc[-1] - hi_52) / hi_52) if hi_52 > 0 else 0.0

        # Volatility regime: short-term vol spike vs long-term baseline
        std_5 = features.get("STD_5", 0.01)
        std_60 = features.get("STD_60", 0.01)
        features["VOLATILITY_REGIME"] = float(std_5 / (std_60 + 1e-8))
    except Exception:
        for k in QUALITY_FEATURE_NAMES:
            features.setdefault(k, 0.0)

    # Cross-sectional rank features default to 0.5 (neutral) at inference time;
    # overwritten during training by build_training_dataset's Pass 3.
    for _x in XSEC_FEATURE_NAMES:
        features.setdefault(_x, 0.5)

    # ── Interaction / cross-feature terms ────────────────────────────────────
    features["IX_RSI_x_ATR"] = features.get("RSI14", 0) * features.get("ATR_PCT", 0)
    features["IX_MOM_x_VOL"] = features.get("MOM_12_1", 0) * features.get("STD_60", 0)
    features["IX_MKT_x_BETA"] = features.get("MKT_ROC_60", 0) * features.get("BETA_60", 0)
    features["IX_VALUE_x_GROWTH"] = features.get("FUND_NET_MARGIN", 0) * features.get("FUND_REV_GROWTH", 0)
    features["IX_FLOW_x_MOM"] = features.get("VMA_5", 0) * features.get("ROC_20", 0)

    # ── V6: Residual alpha & distributional features ─────────────────────────
    try:
        # Residual alpha: ROC minus market beta contribution
        roc_20 = features.get("ROC_20", 0)
        roc_60 = features.get("ROC_60", 0)
        beta_20 = features.get("BETA_20", 1.0)
        beta_60 = features.get("BETA_60", 1.0)
        mkt_roc_20 = features.get("MKT_ROC_20", 0)
        mkt_roc_60 = features.get("MKT_ROC_60", 0)

        residual_20 = roc_20 - (beta_20 * mkt_roc_20)
        residual_60 = roc_60 - (beta_60 * mkt_roc_60)
        features["IX_RESIDUAL_ALPHA_20"] = float(residual_20)
        features["IX_RESIDUAL_ALPHA_60"] = float(residual_60)
        features["IX_ALPHA_CONSISTENCY"] = 1.0 if (residual_20 > 0) == (residual_60 > 0) else 0.0

        # Return distribution features
        returns_20 = close.pct_change().iloc[-20:]
        returns_20 = returns_20.dropna()
        if len(returns_20) >= 10:
            features["SKEW_20"] = float(returns_20.skew())
            features["KURT_20"] = float(returns_20.kurtosis())
        else:
            features["SKEW_20"] = 0.0
            features["KURT_20"] = 0.0
    except Exception:
        for k in RESIDUAL_ALPHA_FEATURE_NAMES:
            features.setdefault(k, 0.0)

    # Return as Series in consistent order, filling any missing with 0
    result = pd.Series({name: features.get(name, 0.0) for name in FEATURE_NAMES})
    # Replace any inf/nan with 0
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return result


def build_enrichment_features(
    options: "Optional[object]" = None,
    analyst: "Optional[object]" = None,
    macro: "Optional[object]" = None,
    current_price: float = 0.0,
) -> dict[str, float]:
    """Build enrichment feature dict from Options/Analyst/Macro model objects.

    Used at inference time. During training, equivalent logic is inlined
    for per-date vectorised lookups.
    """
    feats: dict[str, float] = {f: 0.0 for f in ENRICHMENT_FEATURE_NAMES}

    # Macro features
    if macro is not None:
        vix = getattr(macro, "vix", None)
        feats["MACRO_VIX"] = (vix / 30.0) if vix else 0.0
        y10 = getattr(macro, "ten_year_yield", None)
        feats["MACRO_YIELD_10Y"] = (y10 / 5.0) if y10 else 0.0
        fed = getattr(macro, "fed_funds_rate", None)
        feats["MACRO_FED_RATE"] = (fed / 5.0) if fed else 0.0
        cpi = getattr(macro, "cpi_yoy", None)
        feats["MACRO_CPI_YOY"] = (cpi / 5.0) if cpi else 0.0
        # VIX 5d change can't be computed from a single snapshot — leave at 0

    # Options features
    if options is not None:
        pc_oi = getattr(options, "put_call_ratio_oi", None)
        feats["OPT_PC_RATIO_OI"] = float(pc_oi) if pc_oi is not None else 0.0
        pc_vol = getattr(options, "put_call_ratio_volume", None)
        feats["OPT_PC_RATIO_VOL"] = float(pc_vol) if pc_vol is not None else 0.0
        iv_pct = getattr(options, "iv_percentile_proxy", None)
        feats["OPT_IV_PERCENTILE"] = float(iv_pct) if iv_pct is not None else 0.0
        mp = getattr(options, "max_pain", None)
        if mp and current_price > 0:
            feats["OPT_MAX_PAIN_DIST"] = float((mp - current_price) / current_price)

    # Analyst features
    if analyst is not None:
        br = getattr(analyst, "beat_rate", None)
        feats["ANLST_BEAT_RATE"] = float(br / 100.0) if br is not None else 0.0
        avgsp = getattr(analyst, "avg_surprise_pct", None)
        feats["ANLST_AVG_SURPRISE"] = float(avgsp / 100.0) if avgsp is not None else 0.0
        nu = getattr(analyst, "net_upgrades_90d", None)
        feats["ANLST_NET_UPGRADES"] = float(max(-1, min(1, nu))) if nu is not None else 0.0
        rdist = getattr(analyst, "recommendations_dist", None)
        if rdist:
            sb = rdist.get("strongBuy", 0)
            b  = rdist.get("buy", 0)
            h  = rdist.get("hold", 0)
            s  = rdist.get("sell", 0)
            ss = rdist.get("strongSell", 0)
            total = sb + b + h + s + ss
            if total > 0:
                score = (sb * 1.0 + b * 0.75 + h * 0.5 + s * 0.25 + ss * 0.0) / total
                feats["ANLST_CONSENSUS"] = score

    return feats


def precompute_vix_daily(years: int = 8) -> Optional[pd.DataFrame]:
    """Fetch VIX history from FRED and return daily DataFrame.

    Columns: MACRO_VIX, MACRO_VIX_CHANGE_5D
    Index: DatetimeIndex (daily).

    Falls back to yfinance ^VIX if FRED_API_KEY not available.
    """
    vix_df = None

    # Try FRED first
    try:
        import os
        api_key = os.getenv("FRED_API_KEY")
        if api_key:
            from fredapi import Fred
            fred = Fred(api_key=api_key)
            from datetime import datetime, timedelta
            start = datetime.now() - timedelta(days=int(years * 365.25))
            vix_series = fred.get_series("VIXCLS", observation_start=start)
            if vix_series is not None and len(vix_series.dropna()) > 100:
                vix_df = pd.DataFrame({"raw_vix": vix_series.dropna()})
    except Exception:
        pass

    # Fallback: yfinance ^VIX
    if vix_df is None:
        try:
            import yfinance as yf
            raw = yf.download("^VIX", period=f"{years}y", auto_adjust=True, progress=False)
            if raw is not None and not raw.empty and len(raw) > 100:
                cols = raw.columns
                if isinstance(cols, pd.MultiIndex):
                    cols = [c[0] if isinstance(c, tuple) else c for c in cols]
                    raw.columns = cols
                vix_df = pd.DataFrame({"raw_vix": raw["Close"].astype(float)})
        except Exception:
            pass

    if vix_df is None:
        return None

    vix_df["MACRO_VIX"] = vix_df["raw_vix"] / 30.0
    vix_df["MACRO_VIX_CHANGE_5D"] = vix_df["raw_vix"].pct_change(5).clip(-1, 1)
    vix_df.drop(columns=["raw_vix"], inplace=True)
    vix_df = vix_df.fillna(0.0)
    return vix_df


def get_macro_features_for_date(
    vix_daily: Optional[pd.DataFrame],
    date_str: str,
) -> dict[str, float]:
    """Return macro features for a given date from precomputed VIX.

    Only VIX + VIX_CHANGE_5D are date-varying; other macro features (yield, CPI, fed)
    change slowly enough that a single snapshot suffices for training.
    """
    defaults = {f: 0.0 for f in MACRO_FEATURE_NAMES}
    if vix_daily is None or vix_daily.empty:
        return defaults
    ts = pd.Timestamp(date_str)
    avail = vix_daily[vix_daily.index <= ts]
    if avail.empty:
        return defaults
    row = avail.iloc[-1]
    result = dict(defaults)
    result["MACRO_VIX"] = float(row.get("MACRO_VIX", 0))
    result["MACRO_VIX_CHANGE_5D"] = float(row.get("MACRO_VIX_CHANGE_5D", 0))
    return result


def populate_peer_ranks(
    features_df: pd.DataFrame,
    sector_map: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """Populate PEER_*_RANK columns from cross-sectional ranks.

    At inference, `compute_alpha_features` defaults PEER_*_RANK to 0.5 because
    a single symbol has no peers. When a batch of features is available (e.g.
    during scanning or batch prediction), this helper computes the real ranks
    within the batch so the model receives the signal it was trained on.

    Ranking is performed within sector when a `sector_map` is provided,
    matching the training-time convention (train_ml_model.py pass 3).
    Otherwise the whole batch is treated as a single peer group.

    Returns the mutated DataFrame (also mutates in place for convenience).
    """
    if features_df is None or features_df.empty:
        return features_df

    rank_sources = {
        "PEER_MOM_RANK": "ROC_20",
        "PEER_VALUE_RANK": "FUND_NET_MARGIN",
        "PEER_VOL_RANK": "STD_20",
    }

    # Group-by-sector keys (fallback: all "other" → single group)
    if sector_map:
        groups = features_df.index.to_series().map(
            lambda s: sector_map.get(s, "other")
        )
    else:
        groups = pd.Series("all", index=features_df.index)

    from scipy.stats import rankdata

    for rank_col, src_col in rank_sources.items():
        if src_col not in features_df.columns:
            continue
        new_ranks = features_df[rank_col].copy()
        for _, group_syms in groups.groupby(groups):
            syms = group_syms.index.tolist()
            if len(syms) < 3:
                # Too few peers — leave at whatever was there (0.5 default)
                continue
            vals = features_df.loc[syms, src_col].astype(float).values
            # rankdata returns NaN-safe ordinal ranks when given clean input.
            # Skip groups that are all-NaN / constant (no useful ordering).
            finite = np.isfinite(vals)
            if finite.sum() < 3:
                continue
            clean = vals[finite]
            if clean.std() < 1e-12:
                continue
            pct = rankdata(clean, method="average") / len(clean)
            # Write back only to finite rows
            k = 0
            for sym, ok in zip(syms, finite):
                if ok:
                    new_ranks[sym] = float(pct[k])
                    k += 1
        features_df[rank_col] = new_ranks

    return features_df


def compute_alpha_features_batch(
    history_dict: dict[str, pd.DataFrame],
    min_bars: int = 120,
    sector_map: Optional[dict[str, str]] = None,
    populate_peer_ranks_flag: bool = True,
) -> pd.DataFrame:
    """Compute features for multiple symbols at once.

    When the batch contains ≥3 symbols, cross-sectional peer ranks
    (PEER_MOM_RANK, PEER_VALUE_RANK, PEER_VOL_RANK) are populated from the
    batch itself — fixing the train/serve skew where inference used the
    neutral 0.5 default while the model learned from real training ranks.

    Args:
        history_dict: {symbol: ohlcv_df}
        min_bars: minimum history bars required
        sector_map: optional {symbol: sector} for sector-grouped ranking
                    (matches training Pass 3 convention). If None, all
                    symbols ranked against one another.
        populate_peer_ranks_flag: set False to skip peer-rank population
                    (e.g. when the batch is a single-sector universe and
                    ranks would duplicate other logic).

    Returns:
        DataFrame with shape (n_symbols, n_features), index = symbols.
        Symbols with insufficient data are excluded.
    """
    rows = {}
    for symbol, df in history_dict.items():
        feats = compute_alpha_features(df, min_bars=min_bars)
        if feats is not None:
            rows[symbol] = feats
        else:
            logger.debug(f"Skipped {symbol}: insufficient history ({len(df) if df is not None else 0} bars)")

    if not rows:
        return pd.DataFrame(columns=FEATURE_NAMES)

    batch_df = pd.DataFrame.from_dict(rows, orient="index", columns=FEATURE_NAMES)
    if populate_peer_ranks_flag and len(batch_df) >= 3:
        populate_peer_ranks(batch_df, sector_map=sector_map)
    return batch_df


def build_mkt_context_series(spy_df: Optional[pd.DataFrame]) -> pd.Series:
    """Compute market regime features for the most recent bar of spy_df.

    Returns a Series indexed by MKT_FEATURE_NAMES. If spy_df is None or too
    short, all values are 0.0 (neutral / no-information default).

    Used both during training (per-date lookup) and at inference time.
    """
    neutral = pd.Series({f: 0.0 for f in MKT_FEATURE_NAMES})
    if spy_df is None or len(spy_df) < 21:
        return neutral

    spy = spy_df.copy()
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = [c[0] if isinstance(c, tuple) else c for c in spy.columns]
    spy.columns = [str(c).strip().title() for c in spy.columns]
    if "Close" not in spy.columns:
        return neutral

    close = spy["Close"].astype(float)
    try:
        roc_20 = float(close.iloc[-1] / close.iloc[-21] - 1) if len(close) > 20 else 0.0
        roc_60 = float(close.iloc[-1] / close.iloc[-61] - 1) if len(close) > 60 else 0.0
        ma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else float(close.mean())
        above_200 = 1.0 if close.iloc[-1] > ma_200 else -1.0
        vol_20 = float(close.pct_change().rolling(20).std().iloc[-1]) if len(close) > 20 else 0.0
        if np.isnan(vol_20):
            vol_20 = 0.0
        return pd.Series({
            "MKT_ROC_20": roc_20,
            "MKT_ROC_60": roc_60,
            "MKT_ABOVE_200MA": above_200,
            "MKT_VOL_20": vol_20,
        })
    except Exception:
        return neutral


def precompute_mkt_context(spy_df: pd.DataFrame, min_bars: int = 21) -> dict[str, pd.Series]:
    """Return {date_str: mkt_context_series} for every bar in spy_df.

    Vectorised: uses rolling operations to compute all dates at once, then
    converts to a dict for O(1) lookup during dataset construction.
    """
    spy = spy_df.copy()
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = [c[0] if isinstance(c, tuple) else c for c in spy.columns]
    spy.columns = [str(c).strip().title() for c in spy.columns]
    close = spy["Close"].astype(float)

    roc_20       = close.pct_change(20)
    roc_60       = close.pct_change(60)
    ma_200       = close.rolling(200).mean()
    above_200    = ((close > ma_200).astype(float) * 2 - 1)  # +1.0 or -1.0
    vol_20       = close.pct_change().rolling(20).std()

    ctx: dict[str, pd.Series] = {}
    for i, idx in enumerate(spy.index):
        if i < min_bars:
            continue
        date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
        ctx[date_str] = pd.Series({
            "MKT_ROC_20":      float(roc_20.iloc[i])    if not np.isnan(roc_20.iloc[i])    else 0.0,
            "MKT_ROC_60":      float(roc_60.iloc[i])    if not np.isnan(roc_60.iloc[i])    else 0.0,
            "MKT_ABOVE_200MA": float(above_200.iloc[i]) if not np.isnan(above_200.iloc[i]) else 0.0,
            "MKT_VOL_20":      float(vol_20.iloc[i])    if not np.isnan(vol_20.iloc[i])    else 0.0,
        })
    return ctx


def build_fund_daily(symbol: str, years: int = 8) -> Optional[pd.DataFrame]:
    """Fetch quarterly + annual financials for symbol and return a daily forward-filled DataFrame.

    Columns: FUND_FEATURE_NAMES (gross margin, net margin, ROE, D/E, rev growth, FCF margin).
    Index: DatetimeIndex (daily business days).

    Strategy:
    - Use all available quarterly statements (typically ~12 quarters = 3 years) for TTM ratios.
    - Supplement with annual statements for periods before quarterly coverage (~4 more years).
    - A 60-day reporting lag is applied to quarterly records (10-Q window) and a 90-day lag
      to annual records (10-K window) so we never use data before it was public.
    - Forward-fill from first available record through today + 180 days.

    Returns None if no usable records can be built.
    """
    try:
        import yfinance as yf
    except ImportError:
        return None

    neutral = {f: 0.0 for f in FUND_FEATURE_NAMES}

    def _safe(df, row, col):
        try:
            v = df.loc[row, col]
            return float(v) if pd.notna(v) else None
        except Exception:
            return None

    def _row_vals_from_components(rev, gp, ni, op_cf, capex, eq_now, eq_prev, debt) -> dict:
        rv: dict = dict(neutral)
        avg_eq = (eq_now + eq_prev) / 2 if (eq_now and eq_prev) else eq_now
        if rev and rev > 0:
            if gp  is not None: rv["FUND_GROSS_MARGIN"] = max(-2.0, min(2.0, gp  / rev))
            if ni  is not None: rv["FUND_NET_MARGIN"]   = max(-2.0, min(2.0, ni  / rev))
            if op_cf is not None and capex is not None:
                rv["FUND_FCF_MARGIN"] = max(-2.0, min(2.0, (op_cf + capex) / rev))
        if avg_eq and avg_eq != 0 and ni is not None:
            rv["FUND_ROE"] = max(-2.0, min(2.0, ni / avg_eq))
        if eq_now and eq_now != 0 and debt is not None:
            rv["FUND_DE"] = max(0.0, min(10.0, abs(debt) / abs(eq_now)))
        return rv

    try:
        tk = yf.Ticker(symbol)
        inc_q = tk.quarterly_income_stmt
        bs_q  = tk.quarterly_balance_sheet
        cf_q  = tk.quarterly_cash_flow
        inc_a = tk.income_stmt       # annual (typically 4 years)
        bs_a  = tk.balance_sheet
        cf_a  = tk.cash_flow

        records: list[tuple[pd.Timestamp, dict, int]] = []  # (date, values, lag_days)

        # ── Quarterly records (TTM = rolling 4-quarter sum) ───────────────────
        if inc_q is not None and not inc_q.empty and inc_q.shape[1] >= 4:
            all_qtrs = sorted(inc_q.columns, reverse=False)  # ALL quarters, oldest first

            for q in all_qtrs:
                ttm_cols = [c for c in inc_q.columns if c <= q][:4]  # 4 most recent <= q
                if len(ttm_cols) < 4:
                    continue

                def _ttm(df, row):
                    vals = [_safe(df, row, c) for c in ttm_cols if row in df.index]
                    return sum(v for v in vals if v is not None) or None if any(v is not None for v in vals) else None

                rev   = _ttm(inc_q, "Total Revenue")
                gp    = _ttm(inc_q, "Gross Profit")
                ni    = _ttm(inc_q, "Net Income")
                op_cf = _ttm(cf_q,  "Operating Cash Flow") or _ttm(cf_q, "Total Cash From Operating Activities")
                capex = _ttm(cf_q,  "Capital Expenditure") or _ttm(cf_q, "Capital Expenditures")

                eq_now = _safe(bs_q, "Stockholders Equity", q) or _safe(bs_q, "Total Stockholder Equity", q)
                debt   = _safe(bs_q, "Total Debt",          q) or _safe(bs_q, "Long Term Debt",           q)

                # Revenue growth: compare current TTM vs TTM 1 year ago
                prev_4 = [c for c in inc_q.columns if c <= q - pd.DateOffset(months=9)][:4]
                rev_1y = None
                if len(prev_4) >= 4:
                    vals = [_safe(inc_q, "Total Revenue", c) for c in prev_4]
                    vals_clean = [v for v in vals if v is not None]
                    rev_1y = sum(vals_clean) if len(vals_clean) >= 4 else None

                eq_prev_cols = [c for c in bs_q.columns if c <= q - pd.DateOffset(months=9)]
                eq_prev = None
                if eq_prev_cols:
                    eq_prev = _safe(bs_q, "Stockholders Equity", eq_prev_cols[0]) or \
                              _safe(bs_q, "Total Stockholder Equity", eq_prev_cols[0])

                rv = _row_vals_from_components(rev, gp, ni, op_cf, capex, eq_now, eq_prev, debt)
                if rev and rev_1y and rev_1y > 0:
                    rv["FUND_REV_GROWTH"] = max(-1.0, min(2.0, rev / rev_1y - 1))
                records.append((pd.Timestamp(q), rv, 60))

        # ── Annual records (supplement earlier periods not covered by quarterly) ──
        earliest_qtr = records[0][0] if records else pd.Timestamp("2100-01-01")
        if inc_a is not None and not inc_a.empty:
            annual_cols = sorted(inc_a.columns, reverse=False)
            for q in annual_cols:
                if q >= earliest_qtr:
                    continue  # quarterly already covers this period
                rev   = _safe(inc_a, "Total Revenue", q)
                gp    = _safe(inc_a, "Gross Profit",  q)
                ni    = _safe(inc_a, "Net Income",    q)
                op_cf = _safe(cf_a, "Operating Cash Flow", q) or _safe(cf_a, "Total Cash From Operating Activities", q)
                capex = _safe(cf_a, "Capital Expenditure", q) or _safe(cf_a, "Capital Expenditures", q)
                eq_now = _safe(bs_a, "Stockholders Equity", q) or _safe(bs_a, "Total Stockholder Equity", q)
                debt   = _safe(bs_a, "Total Debt",          q) or _safe(bs_a, "Long Term Debt",           q)

                # Revenue growth: compare with previous annual year
                prev_annual = [c for c in inc_a.columns if c < q]
                rev_1y = _safe(inc_a, "Total Revenue", max(prev_annual)) if prev_annual else None
                eq_prev = None
                if prev_annual:
                    eq_prev = _safe(bs_a, "Stockholders Equity", max(prev_annual)) or \
                              _safe(bs_a, "Total Stockholder Equity", max(prev_annual))

                rv = _row_vals_from_components(rev, gp, ni, op_cf, capex, eq_now, eq_prev, debt)
                if rev and rev_1y and rev_1y > 0:
                    rv["FUND_REV_GROWTH"] = max(-1.0, min(2.0, rev / rev_1y - 1))
                records.append((pd.Timestamp(q), rv, 90))  # 90-day lag for 10-K

        if not records:
            return None

        records.sort(key=lambda x: x[0])

        # ── Apply per-record reporting lag, then forward-fill to daily ─────────
        idx_dates = [t + pd.DateOffset(days=lag) for t, _, lag in records]
        data = [rv for _, rv, _ in records]

        combined_df = pd.DataFrame(data, index=pd.DatetimeIndex(idx_dates),
                                   columns=FUND_FEATURE_NAMES)
        combined_df.sort_index(inplace=True)
        combined_df = combined_df[~combined_df.index.duplicated(keep="last")]

        from_date = combined_df.index[0]
        to_date   = pd.Timestamp.now() + pd.DateOffset(days=180)
        bdays = pd.bdate_range(from_date, to_date)
        daily_df = combined_df.reindex(bdays).ffill()
        return daily_df.dropna(how="all")

    except Exception as e:
        logger.debug(f"build_fund_daily({symbol}): {e}")
        return None


def get_fund_features_for_date(fund_daily: pd.DataFrame, date_str: str) -> dict[str, float]:
    """Look up fundamental features available on or before date_str.

    Returns a dict keyed by FUND_FEATURE_NAMES. Falls back to zeros if date
    precedes the available history or fund_daily is None.
    """
    if fund_daily is None or fund_daily.empty:
        return {f: 0.0 for f in FUND_FEATURE_NAMES}
    ts = pd.Timestamp(date_str)
    available = fund_daily[fund_daily.index <= ts]
    if available.empty:
        return {f: 0.0 for f in FUND_FEATURE_NAMES}
    row = available.iloc[-1]
    return {f: float(row.get(f, 0.0)) for f in FUND_FEATURE_NAMES}
