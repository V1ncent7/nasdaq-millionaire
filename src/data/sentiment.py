import logging
import os
from datetime import datetime, timedelta

from .models import SentimentData

logger = logging.getLogger(__name__)

POSITIVE_WORDS = {
    "beat", "surge", "surges", "growth", "rally", "upgrade", "bullish",
    "strong", "record", "soar", "soars", "jumps", "gains", "positive",
    "outperform", "buy", "raise", "raises", "upside", "boom", "profit",
}
NEGATIVE_WORDS = {
    "miss", "drop", "drops", "decline", "downgrade", "bearish", "weak",
    "concern", "risk", "lawsuit", "investigation", "crash", "plunge",
    "loss", "sell", "cut", "cuts", "downside", "fear", "slump", "warning",
}


def _heuristic_sentiment(headlines: list[str]) -> str:
    pos = neg = 0
    for h in headlines:
        words = set(h.lower().split())
        pos += len(words & POSITIVE_WORDS)
        neg += len(words & NEGATIVE_WORDS)
    if pos > neg * 1.5:
        return "mostly positive"
    if neg > pos * 1.5:
        return "mostly negative"
    if pos == 0 and neg == 0:
        return "neutral"
    return "mixed"


class SentimentDataFetcher:

    def __init__(self):
        self.finnhub_client = None
        api_key = os.getenv("FINNHUB_API_KEY")
        if api_key:
            try:
                import finnhub
                self.finnhub_client = finnhub.Client(api_key=api_key)
            except ImportError:
                logger.warning("finnhub-python not installed, news sentiment disabled")

    def fetch_sentiment(self, symbol: str, news_days: int = 7) -> SentimentData:
        # --- Fear & Greed Index ---
        fg_score = None
        fg_rating = None
        try:
            import fear_greed
            fg = fear_greed.get()
            fg_score = fg["score"]
            fg_rating = fg["rating"]
        except ImportError:
            logger.warning("fear-greed package not installed")
        except Exception as e:
            logger.warning(f"Failed to fetch Fear & Greed Index: {e}")

        # --- Finnhub news ---
        headlines: list[str] = []
        if self.finnhub_client:
            try:
                from_date = (datetime.today() - timedelta(days=news_days)).strftime("%Y-%m-%d")
                to_date = datetime.today().strftime("%Y-%m-%d")
                news = self.finnhub_client.company_news(symbol, _from=from_date, to=to_date)
                headlines = [item["headline"] for item in (news or [])[:15]]
            except Exception as e:
                logger.warning(f"Failed to fetch news for {symbol}: {e}")

        sentiment_summary = _heuristic_sentiment(headlines) if headlines else "no news data available"

        return SentimentData(
            fear_greed_score=fg_score,
            fear_greed_rating=fg_rating,
            news_headlines=headlines,
            news_sentiment_summary=sentiment_summary,
        )
