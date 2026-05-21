import logging
from io import StringIO

import pandas as pd
import yfinance as yf

from .models import EarningsInfo, FundamentalData, PriceData

logger = logging.getLogger(__name__)


# NOTE on curl_cffi: yfinance 0.2.x requires a curl_cffi session — passing a
# plain requests.Session is rejected at runtime ("Yahoo API requires curl_cffi
# session"). curl_cffi 0.13 on macOS has a TLS bug ("curl: (35) OPENSSL_internal:
# invalid library") that kills intermittent requests under concurrency;
# curl_cffi 0.12 is stable. See requirements pin.


class MarketDataFetcher:

    def fetch_price_data(self, symbol: str, period: str = "3mo") -> PriceData:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        hist = ticker.history(period=period)

        if hist.empty:
            raise ValueError(f"No price history for {symbol}")

        current_price = info.get("currentPrice") or info.get("regularMarketPrice") or float(hist["Close"].iloc[-1])
        previous_close = info.get("previousClose") or info.get("regularMarketPreviousClose", current_price)
        change_pct = ((current_price - previous_close) / previous_close * 100) if previous_close else 0.0

        # Build compact CSV of last 60 trading days for LLM context
        tail = hist[["Open", "High", "Low", "Close", "Volume"]].tail(60)
        tail.index = tail.index.strftime("%Y-%m-%d")
        buf = StringIO()
        tail.to_csv(buf, float_format="%.2f")
        history_csv = buf.getvalue()

        return PriceData(
            symbol=symbol,
            current_price=round(current_price, 2),
            previous_close=round(previous_close, 2),
            change_pct=round(change_pct, 2),
            high_52w=round(info.get("fiftyTwoWeekHigh", 0), 2),
            low_52w=round(info.get("fiftyTwoWeekLow", 0), 2),
            volume=int(info.get("volume", 0)),
            avg_volume=int(info.get("averageVolume", 0)),
            history_csv=history_csv,
        )

    def fetch_fundamentals(self, symbol: str) -> FundamentalData:
        ticker = yf.Ticker(symbol)
        info = ticker.info

        # Analyst recommendation — use recommendationKey (more reliable)
        analyst_rec = info.get("recommendationKey")
        if not analyst_rec:
            try:
                recs = ticker.recommendations
                if recs is not None and not recs.empty:
                    last = recs.iloc[-1]
                    analyst_rec = str(last.get("To Grade", last.get("strongBuy", "")))
            except Exception:
                pass

        # Fetch quarterly financial history for YoY/QoQ comparison
        quarterly_table = self._build_quarterly_table(ticker)

        # V3: Institutional ownership, short interest, insider activity
        institutional_pct = info.get("heldPercentInstitutions")
        if institutional_pct:
            institutional_pct = round(institutional_pct * 100, 2)

        short_pct = info.get("shortPercentOfFloat")
        if short_pct:
            short_pct = round(short_pct * 100, 2)

        insider_buys, insider_sells, insider_summary = self._fetch_insider_activity(ticker)

        return FundamentalData(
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
            analyst_recommendation=analyst_rec,
            quarterly_financials=quarterly_table,
            institutional_pct=institutional_pct,
            short_pct_float=short_pct,
            insider_buys_6m=insider_buys,
            insider_sells_6m=insider_sells,
            insider_net_summary=insider_summary,
        )

    def _fetch_insider_activity(self, ticker) -> tuple[int | None, int | None, str | None]:
        """Fetch insider transactions summary from yfinance."""
        try:
            transactions = ticker.insider_transactions
            if transactions is None or transactions.empty:
                return None, None, None

            # Filter to last 6 months
            cutoff = pd.Timestamp.now() - pd.Timedelta(days=180)
            if "Start Date" in transactions.columns:
                date_col = "Start Date"
            elif "startDate" in transactions.columns:
                date_col = "startDate"
            else:
                # Can't determine date column
                return None, None, None

            recent = transactions[pd.to_datetime(transactions[date_col]) > cutoff]
            if recent.empty:
                return 0, 0, "No insider activity in last 6 months"

            # Count buys vs sells
            text_col = "Text" if "Text" in recent.columns else "text"
            if text_col not in recent.columns:
                return None, None, None

            buys = recent[text_col].str.contains("Purchase|Buy|Acquisition", case=False, na=False).sum()
            sells = recent[text_col].str.contains("Sale|Sell|Disposition", case=False, na=False).sum()

            if buys > sells * 2:
                summary = f"Strong insider buying ({buys} buys vs {sells} sells in 6mo)"
            elif buys > sells:
                summary = f"Net insider buying ({buys} buys vs {sells} sells in 6mo)"
            elif sells > buys * 2:
                summary = f"Heavy insider selling ({sells} sells vs {buys} buys in 6mo)"
            elif sells > buys:
                summary = f"Net insider selling ({sells} sells vs {buys} buys in 6mo)"
            else:
                summary = f"Mixed insider activity ({buys} buys, {sells} sells in 6mo)"

            return int(buys), int(sells), summary
        except Exception as e:
            logger.debug(f"Insider data unavailable: {e}")
            return None, None, None

    def _build_quarterly_table(self, ticker) -> str | None:
        """Build a formatted quarterly financials table with YoY/QoQ changes."""
        try:
            qi = ticker.quarterly_income_stmt
            if qi is None or qi.empty:
                return None

            metrics = [
                ("Total Revenue", "Revenue"),
                ("Net Income", "Net Income"),
                ("Gross Profit", "Gross Profit"),
                ("Operating Income", "Op. Income"),
                ("Diluted EPS", "EPS (Diluted)"),
            ]

            def fmt_b(val):
                """Format large numbers as $XB or $XM."""
                if pd.isna(val) or val is None:
                    return "N/A"
                if isinstance(val, float) and abs(val) < 100:
                    return f"${val:.2f}"  # EPS
                if abs(val) >= 1e9:
                    return f"${val / 1e9:.1f}B"
                if abs(val) >= 1e6:
                    return f"${val / 1e6:.0f}M"
                return f"${val:,.0f}"

            def pct_change(new, old):
                if old is None or new is None or pd.isna(old) or pd.isna(new) or old == 0:
                    return "N/A"
                return f"{(new - old) / abs(old) * 100:+.1f}%"

            # Take up to 5 most recent quarters
            cols = qi.columns[:5]
            quarter_labels = [c.strftime("%Y-Q%q").replace("Q%q", f"Q{(c.month - 1) // 3 + 1}") if hasattr(c, 'strftime') else str(c) for c in cols]
            # Simpler quarter label
            quarter_labels = []
            for c in cols:
                q = (c.month - 1) // 3 + 1
                quarter_labels.append(f"{c.year}-Q{q}")

            lines = ["Quarterly Financials (source: yfinance, real-time)"]
            lines.append(f"{'Metric':<15} | " + " | ".join(f"{ql:>10}" for ql in quarter_labels) + " | QoQ     | YoY")
            lines.append("-" * (18 + 13 * len(quarter_labels) + 20))

            for field_name, display_name in metrics:
                if field_name not in qi.index:
                    continue
                row = qi.loc[field_name]
                vals = [row.get(c) for c in cols]
                formatted = [fmt_b(v) for v in vals]

                # QoQ: most recent vs previous quarter
                qoq = pct_change(vals[0], vals[1]) if len(vals) >= 2 else "N/A"
                # YoY: most recent vs same quarter last year (4 quarters ago)
                yoy = pct_change(vals[0], vals[4]) if len(vals) >= 5 else "N/A"

                lines.append(
                    f"{display_name:<15} | "
                    + " | ".join(f"{v:>10}" for v in formatted)
                    + f" | {qoq:>7} | {yoy}"
                )

            # Add gross margin row
            if "Total Revenue" in qi.index and "Gross Profit" in qi.index:
                rev_row = qi.loc["Total Revenue"]
                gp_row = qi.loc["Gross Profit"]
                margins = []
                for c in cols:
                    r, g = rev_row.get(c), gp_row.get(c)
                    if r and g and not pd.isna(r) and not pd.isna(g) and r > 0:
                        margins.append(f"{g / r * 100:.1f}%")
                    else:
                        margins.append("N/A")
                lines.append(
                    f"{'Gross Margin':<15} | "
                    + " | ".join(f"{m:>10}" for m in margins)
                    + " |         |"
                )

            return "\n".join(lines)

        except Exception as e:
            logger.debug(f"Quarterly financials unavailable: {e}")
            return None

    def fetch_earnings_info(self, symbol: str, warning_days: int = 7) -> EarningsInfo:
        ticker = yf.Ticker(symbol)
        try:
            dates = ticker.get_earnings_dates(limit=4)
            if dates is not None and not dates.empty:
                now = pd.Timestamp.now(tz=dates.index.tz)
                future_dates = dates.index[dates.index > now]
                if len(future_dates) > 0:
                    next_date = future_dates[-1]
                    # Use tz-aware subtraction to avoid timezone mismatch
                    days_until = (next_date - now).days
                    return EarningsInfo(
                        symbol=symbol,
                        next_earnings_date=next_date.to_pydatetime(),
                        days_until_earnings=days_until,
                        is_warning=(0 <= days_until <= warning_days),
                    )
        except Exception as e:
            logger.debug(f"Earnings dates unavailable for {symbol}: {e}")
        return EarningsInfo(symbol=symbol)

    def get_history_dataframe(self, symbol: str, period: str = "3mo") -> pd.DataFrame:
        ticker = yf.Ticker(symbol)
        return ticker.history(period=period)
