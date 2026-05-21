"""Chart generation using mplfinance: candlestick + indicators → PNG."""

import logging
import tempfile

import pandas as pd

logger = logging.getLogger(__name__)


def generate_chart(
    symbol: str,
    history_df: pd.DataFrame,
    indicators: list[str] | None = None,
    style: str = "yahoo",
    period_days: int = 60,
) -> str | None:
    """Generate candlestick chart with indicators. Returns path to PNG file."""
    try:
        import mplfinance as mpf
        import ta as ta_lib
    except ImportError:
        logger.warning("mplfinance not installed, chart generation disabled")
        return None

    df = history_df.tail(period_days).copy()
    if df.empty or len(df) < 10:
        return None

    if not isinstance(df.index, pd.DatetimeIndex):
        return None

    indicators = indicators or ["sma20", "sma50", "volume", "rsi"]
    add_plots = []
    close = df["Close"]

    if "sma20" in indicators:
        df["SMA20"] = ta_lib.trend.SMAIndicator(close, window=20).sma_indicator()
        add_plots.append(mpf.make_addplot(df["SMA20"], color="blue", width=0.8))

    if "sma50" in indicators:
        df["SMA50"] = ta_lib.trend.SMAIndicator(close, window=50).sma_indicator()
        add_plots.append(mpf.make_addplot(df["SMA50"], color="orange", width=0.8))

    if "rsi" in indicators:
        df["RSI"] = ta_lib.momentum.RSIIndicator(close, window=14).rsi()
        add_plots.append(mpf.make_addplot(df["RSI"], panel=2, color="purple", ylabel="RSI"))

    tmp = tempfile.NamedTemporaryFile(suffix=".png", prefix=f"chart_{symbol}_", delete=False)
    tmp.close()

    try:
        mpf.plot(
            df,
            type="candle",
            style=style,
            title=f"\n{symbol} — {period_days}D Chart",
            ylabel="Price ($)",
            volume="volume" in indicators,
            addplot=add_plots if add_plots else None,
            savefig=dict(fname=tmp.name, dpi=150, bbox_inches="tight"),
            figsize=(12, 8),
        )
        logger.info(f"Chart saved: {tmp.name}")
        return tmp.name
    except Exception as e:
        logger.error(f"Chart generation failed for {symbol}: {e}")
        return None
