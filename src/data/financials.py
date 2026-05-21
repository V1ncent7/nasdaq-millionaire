"""Financial statements fetcher — balance sheet, cash flow, and dividend analysis.

Uses yfinance's full financial statement APIs to provide deeper fundamental
data beyond what MarketDataFetcher captures from ticker.info.
"""

import logging
from typing import Optional

import yfinance as yf

from .models import BalanceSheetData, CashFlowData, FinancialStatements

logger = logging.getLogger(__name__)


class FinancialStatementsFetcher:
    """Fetches and analyzes balance sheet, cash flow, and dividend data."""

    def fetch(self, symbol: str) -> FinancialStatements:
        """Fetch financial statements for a symbol.

        Returns FinancialStatements with balance sheet ratios, cash flow
        quality metrics, and dividend sustainability analysis.
        """
        ticker = yf.Ticker(symbol)

        balance_sheet = self._fetch_balance_sheet(ticker, symbol)
        cash_flow = self._fetch_cash_flow(ticker, symbol)
        dividend_summary = self._fetch_dividend_history(ticker, symbol)

        return FinancialStatements(
            symbol=symbol,
            balance_sheet=balance_sheet,
            cash_flow=cash_flow,
            dividend_history_summary=dividend_summary,
        )

    def _fetch_balance_sheet(self, ticker, symbol: str) -> Optional[BalanceSheetData]:
        """Extract key balance sheet ratios."""
        try:
            bs = ticker.quarterly_balance_sheet
            if bs is None or bs.empty:
                bs = ticker.balance_sheet
            if bs is None or bs.empty:
                return None

            # Use most recent column (latest quarter)
            latest = bs.iloc[:, 0]

            def _get(name):
                """Safely get a value from the balance sheet."""
                if name in latest.index:
                    v = latest[name]
                    if v is not None and v == v:  # not NaN
                        return float(v)
                return None

            total_current_assets = _get("Current Assets") or _get("Total Current Assets")
            total_current_liabilities = _get("Current Liabilities") or _get("Total Current Liabilities")
            inventory = _get("Inventory") or 0.0
            cash = _get("Cash And Cash Equivalents") or _get("Cash Cash Equivalents And Short Term Investments")
            total_debt = _get("Total Debt") or _get("Long Term Debt")

            current_ratio = None
            quick_ratio = None
            cash_ratio = None
            working_capital = None

            if total_current_assets and total_current_liabilities and total_current_liabilities > 0:
                current_ratio = round(total_current_assets / total_current_liabilities, 2)
                quick_ratio = round((total_current_assets - (inventory or 0)) / total_current_liabilities, 2)
                working_capital = total_current_assets - total_current_liabilities

            if cash and total_current_liabilities and total_current_liabilities > 0:
                cash_ratio = round(cash / total_current_liabilities, 2)

            # Build formatted table
            table = self._format_balance_sheet_table(bs)

            return BalanceSheetData(
                current_ratio=current_ratio,
                quick_ratio=quick_ratio,
                cash_ratio=cash_ratio,
                total_debt=total_debt,
                total_cash=cash,
                working_capital=working_capital,
                formatted_table=table,
            )

        except Exception as e:
            logger.warning(f"Balance sheet fetch failed for {symbol}: {e}")
            return None

    def _fetch_cash_flow(self, ticker, symbol: str) -> Optional[CashFlowData]:
        """Extract cash flow quality metrics."""
        try:
            cf = ticker.quarterly_cash_flow
            if cf is None or cf.empty:
                cf = ticker.cash_flow
            if cf is None or cf.empty:
                return None

            latest = cf.iloc[:, 0]

            def _get(name):
                if name in latest.index:
                    v = latest[name]
                    if v is not None and v == v:
                        return float(v)
                return None

            operating_cf = _get("Operating Cash Flow") or _get("Total Cash From Operating Activities")
            capex = _get("Capital Expenditure") or _get("Capital Expenditures")
            buyback = _get("Repurchase Of Capital Stock") or _get("Common Stock Repurchased")
            dividend_paid = _get("Cash Dividends Paid") or _get("Common Stock Dividend Paid")
            net_income = _get("Net Income") or _get("Net Income From Continuing Operations")

            fcf = None
            if operating_cf is not None and capex is not None:
                fcf = operating_cf + capex  # capex is typically negative

            # OCF / Net Income quality ratio
            ocf_to_ni = None
            if operating_cf and net_income and net_income != 0:
                ocf_to_ni = round(operating_cf / net_income, 2)

            # CapEx / Revenue
            capex_to_rev = None
            try:
                inc = ticker.quarterly_income_stmt
                if inc is not None and not inc.empty:
                    revenue = None
                    for name in ["Total Revenue", "Revenue"]:
                        if name in inc.index:
                            v = inc.loc[name].iloc[0]
                            if v is not None and v == v:
                                revenue = float(v)
                                break
                    if revenue and capex and revenue > 0:
                        capex_to_rev = round(abs(capex) / revenue * 100, 2)
            except Exception:
                pass

            # FCF trend (compare last 3-4 quarters)
            fcf_trend = self._compute_fcf_trend(cf)

            # Build formatted table
            table = self._format_cash_flow_table(cf)

            return CashFlowData(
                operating_cf=operating_cf,
                capex=capex,
                fcf=fcf,
                fcf_trend=fcf_trend,
                ocf_to_net_income=ocf_to_ni,
                capex_to_revenue=capex_to_rev,
                buyback_amount=buyback,
                dividend_paid=dividend_paid,
                formatted_table=table,
            )

        except Exception as e:
            logger.warning(f"Cash flow fetch failed for {symbol}: {e}")
            return None

    def _compute_fcf_trend(self, cf) -> Optional[str]:
        """Determine FCF trend across available quarters."""
        try:
            fcf_values = []
            for col in cf.columns[:4]:  # Last 4 quarters
                q = cf[col]
                ocf = None
                capex = None
                for name in ["Operating Cash Flow", "Total Cash From Operating Activities"]:
                    if name in q.index and q[name] == q[name]:
                        ocf = float(q[name])
                        break
                for name in ["Capital Expenditure", "Capital Expenditures"]:
                    if name in q.index and q[name] == q[name]:
                        capex = float(q[name])
                        break
                if ocf is not None and capex is not None:
                    fcf_values.append(ocf + capex)

            if len(fcf_values) < 2:
                return None

            # Compare newest vs oldest
            if fcf_values[0] > fcf_values[-1] * 1.1:
                return "improving"
            elif fcf_values[0] < fcf_values[-1] * 0.9:
                return "declining"
            return "stable"

        except Exception:
            return None

    def _fetch_dividend_history(self, ticker, symbol: str) -> Optional[str]:
        """Analyze dividend payment history and sustainability."""
        try:
            divs = ticker.dividends
            if divs is None or divs.empty:
                return "No dividend history"

            # Recent dividends (last 3 years)
            recent = divs.last("3Y")
            if recent.empty:
                return "No recent dividends (last 3 years)"

            payments_per_year = len(recent) / 3.0
            latest_div = float(recent.iloc[-1])
            total_annual = float(recent.last("1Y").sum()) if len(recent.last("1Y")) > 0 else latest_div * payments_per_year

            # Check growth
            if len(recent) >= 8:
                first_half = float(recent.iloc[:len(recent) // 2].mean())
                second_half = float(recent.iloc[len(recent) // 2:].mean())
                if first_half > 0:
                    growth = (second_half - first_half) / first_half * 100
                    growth_str = f"Dividend growth: {growth:+.1f}% (recent vs prior)"
                else:
                    growth_str = "Dividend growth: N/A"
            else:
                growth_str = "Insufficient history for growth calculation"

            return (
                f"Payments/year: ~{payments_per_year:.0f} | "
                f"Latest: ${latest_div:.4f} | "
                f"Annual est: ${total_annual:.2f} | "
                f"{growth_str}"
            )

        except Exception as e:
            logger.debug(f"Dividend history fetch failed for {symbol}: {e}")
            return None

    def _format_balance_sheet_table(self, bs) -> Optional[str]:
        """Format balance sheet into a readable table (last 4 quarters)."""
        try:
            cols = bs.columns[:4]
            key_rows = [
                "Total Assets", "Total Current Assets", "Cash And Cash Equivalents",
                "Total Liabilities Net Minority Interest", "Total Current Liabilities",
                "Total Debt", "Long Term Debt", "Stockholders Equity",
                "Total Stockholders Equity",
            ]

            def _fmt_b(val):
                if val is None or val != val:
                    return "N/A"
                if abs(val) >= 1e9:
                    return f"${val / 1e9:.1f}B"
                if abs(val) >= 1e6:
                    return f"${val / 1e6:.0f}M"
                return f"${val:,.0f}"

            lines = []
            headers = [c.strftime("%Y-%m") if hasattr(c, "strftime") else str(c)[:7] for c in cols]
            lines.append(f"{'Metric':<35} " + "  ".join(f"{h:>12}" for h in headers))
            lines.append("-" * (35 + 14 * len(headers)))

            for row_name in key_rows:
                if row_name in bs.index:
                    vals = [_fmt_b(bs.loc[row_name, c]) for c in cols]
                    lines.append(f"{row_name:<35} " + "  ".join(f"{v:>12}" for v in vals))

            return "\n".join(lines) if len(lines) > 2 else None

        except Exception:
            return None

    def _format_cash_flow_table(self, cf) -> Optional[str]:
        """Format cash flow into a readable table (last 4 quarters)."""
        try:
            cols = cf.columns[:4]
            key_rows = [
                "Operating Cash Flow", "Capital Expenditure",
                "Free Cash Flow", "Cash Dividends Paid",
                "Repurchase Of Capital Stock", "Net Income",
            ]

            def _fmt_b(val):
                if val is None or val != val:
                    return "N/A"
                if abs(val) >= 1e9:
                    return f"${val / 1e9:.1f}B"
                if abs(val) >= 1e6:
                    return f"${val / 1e6:.0f}M"
                return f"${val:,.0f}"

            lines = []
            headers = [c.strftime("%Y-%m") if hasattr(c, "strftime") else str(c)[:7] for c in cols]
            lines.append(f"{'Metric':<35} " + "  ".join(f"{h:>12}" for h in headers))
            lines.append("-" * (35 + 14 * len(headers)))

            for row_name in key_rows:
                if row_name in cf.index:
                    vals = [_fmt_b(cf.loc[row_name, c]) for c in cols]
                    lines.append(f"{row_name:<35} " + "  ".join(f"{v:>12}" for v in vals))

            return "\n".join(lines) if len(lines) > 2 else None

        except Exception:
            return None
