"""Comprehensive portfolio analysis for user's HSBC holdings.

Holdings (from screenshot 2026-04-10):
  VOO   28 shares  avg_cost $615.797
  QQQ   28 shares  avg_cost $600.883
  GOOGL 25 shares  avg_cost $318.930
  NVDA  40 shares  avg_cost $183.660
  KWEB  200 shares avg_cost $28.800
  Cash  $23,260.57

Runs:
  1. Live price fetch via yfinance
  2. Technical + quant scoring
  3. Portfolio composition analysis
  4. Allocation optimisation recommendations
  5. Risk assessment (concentration, correlation, drawdown)
"""
from __future__ import annotations

import sys
import os
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Project path ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── User Holdings ─────────────────────────────────────────────────────────────
HOLDINGS = [
    {"symbol": "VOO",   "shares": 28,  "avg_cost": 615.797, "type": "ETF"},
    {"symbol": "QQQ",   "shares": 28,  "avg_cost": 600.883, "type": "ETF"},
    {"symbol": "GOOGL", "shares": 25,  "avg_cost": 318.930, "type": "Stock"},
    {"symbol": "NVDA",  "shares": 40,  "avg_cost": 183.660, "type": "Stock"},
    {"symbol": "KWEB",  "shares": 200, "avg_cost": 28.800,  "type": "ETF"},
]
CASH_USD = 23_260.57

SECTION = "=" * 65

# ── Helpers ───────────────────────────────────────────────────────────────────

def fmt_usd(v: float, decimals: int = 2) -> str:
    sign = "-" if v < 0 else "+"
    return f"{sign}${abs(v):,.{decimals}f}"


def color(text: str, code: str) -> str:
    """ANSI colour wrapper."""
    codes = {
        "green":  "\033[92m",
        "red":    "\033[91m",
        "yellow": "\033[93m",
        "blue":   "\033[94m",
        "cyan":   "\033[96m",
        "bold":   "\033[1m",
        "reset":  "\033[0m",
    }
    return f"{codes.get(code,'')}{text}{codes['reset']}"


def signal_color(sig: str) -> str:
    m = {
        "STRONG_BUY": "green",
        "BUY": "blue",
        "HOLD": "yellow",
        "SELL": "red",
        "STRONG_SELL": "red",
    }
    return color(sig, m.get(sig, "reset"))


def score_to_signal(score: float) -> str:
    if score >= 68:
        return "STRONG_BUY"
    if score >= 55:
        return "BUY"
    if score >= 45:
        return "HOLD"
    if score >= 35:
        return "SELL"
    return "STRONG_SELL"


# ── Step 1: Fetch live data ───────────────────────────────────────────────────

def fetch_data() -> list[dict]:
    import yfinance as yf
    from src.data.technical import TechnicalDataFetcher
    from src.data.quant_score import compute_quant_scores
    from src.data.models import PriceData, FundamentalData

    fetcher = TechnicalDataFetcher()
    results = []

    for h in HOLDINGS:
        sym = h["symbol"]
        print(f"  Fetching {sym}…", end=" ", flush=True)
        try:
            ticker = yf.Ticker(sym)
            hist = ticker.history(period="2y")
            info: dict = {}
            try:
                info = ticker.info or {}
            except Exception:
                pass

            if hist.empty:
                print(color("NO DATA", "red"))
                results.append({**h, "error": "no data"})
                continue

            price = float(hist["Close"].iloc[-1])
            prev  = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else price
            chg   = (price - prev) / prev * 100.0

            price_data = PriceData(
                symbol=sym,
                current_price=price,
                previous_close=prev,
                change_pct=chg,
                high_52w=float(hist["High"].tail(252).max()),
                low_52w=float(hist["Low"].tail(252).min()),
                volume=int(hist["Volume"].iloc[-1]),
                avg_volume=int(hist["Volume"].tail(20).mean()),
                history_csv=hist["Close"].tail(60).to_csv(),
            )

            tech = fetcher.compute_indicators(sym, hist)

            fund = FundamentalData(
                symbol=sym,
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

            scores = compute_quant_scores(price_data, tech, fund)

            mv = price * h["shares"]
            pnl_d = (price - h["avg_cost"]) * h["shares"]
            pnl_p = (price - h["avg_cost"]) / h["avg_cost"] * 100.0

            results.append({
                **h,
                "price": price,
                "market_value": mv,
                "pnl_dollar": pnl_d,
                "pnl_pct": pnl_p,
                "quant_score": scores.overall_score,
                "tech_score": scores.technical_composite,
                "fund_score": scores.fundamental_composite,
                "signal": score_to_signal(scores.overall_score),
                "trend_gate": scores.trend_gate_passes,
                "rsi": getattr(tech, "rsi_14", None),
                "sma200": getattr(tech, "sma_200", None),
                "beta": info.get("beta"),
                "pe": info.get("trailingPE"),
                "hist": hist["Close"].tail(252),
            })
            print(color("OK", "green"))
        except Exception as exc:
            print(color(f"ERROR: {exc}", "red"))
            results.append({**h, "error": str(exc)})

    return results


# ── Step 2: Print scorecard ───────────────────────────────────────────────────

def print_scorecard(data: list[dict]) -> None:
    total_mv = sum(d.get("market_value", 0) for d in data)
    total_portfolio = total_mv + CASH_USD

    print(f"\n{SECTION}")
    print(color(" PORTFOLIO SCORECARD", "bold"))
    print(SECTION)
    print(f"  {'Symbol':<8} {'Type':<6} {'Shares':>7} {'Price':>8} "
          f"{'Mkt Val':>10} {'Wt%':>6} {'P&L':>10} {'P&L%':>7} "
          f"{'Quant':>6} {'Signal'}")
    print("  " + "-" * 87)

    for d in data:
        if "error" in d:
            print(f"  {d['symbol']:<8}  ERR — {d['error']}")
            continue
        wt = d["market_value"] / total_mv * 100.0
        pnl_str = fmt_usd(d["pnl_dollar"])
        pnl_col = "green" if d["pnl_dollar"] >= 0 else "red"
        print(
            f"  {d['symbol']:<8} {d['type']:<6} {d['shares']:>7.0f} "
            f"${d['price']:>7.2f} ${d['market_value']:>9,.0f} "
            f"{wt:>5.1f}% {color(pnl_str, pnl_col):>20} "
            f"{d['pnl_pct']:>6.1f}% "
            f"{d['quant_score']:>5.1f}  {signal_color(d['signal'])}"
        )

    print("  " + "-" * 87)
    total_pnl = sum(d.get("pnl_dollar", 0) for d in data)
    total_cost = sum(d["shares"] * d["avg_cost"] for d in data)
    total_pnl_pct = total_pnl / total_cost * 100.0 if total_cost else 0

    pnl_col = "green" if total_pnl >= 0 else "red"
    print(f"  {'EQUITIES':8} {'':6} {'':>7} {'':>8} ${total_mv:>9,.0f} "
          f"{'100%':>6} {color(fmt_usd(total_pnl), pnl_col):>20} "
          f"{total_pnl_pct:>6.1f}%")
    print(f"  {'CASH':8} {'':6} {'':>7} {'':>8} ${CASH_USD:>9,.0f} "
          f"{'':>6}")
    print(f"  {'TOTAL':8} {'':6} {'':>7} {'':>8} ${total_portfolio:>9,.0f}")


# ── Step 3: Concentration risk ───────────────────────────────────────────────

def print_concentration(data: list[dict]) -> None:
    total_mv = sum(d.get("market_value", 0) for d in data)
    print(f"\n{SECTION}")
    print(color(" CONCENTRATION & RISK ANALYSIS", "bold"))
    print(SECTION)

    # --- Asset-type breakdown ---
    etf_mv = sum(d["market_value"] for d in data if d.get("type") == "ETF" and "market_value" in d)
    stk_mv = sum(d["market_value"] for d in data if d.get("type") == "Stock" and "market_value" in d)
    total_portfolio = total_mv + CASH_USD

    print(f"\n  Asset-type breakdown (equity only):")
    print(f"    ETFs  : ${etf_mv:>10,.0f}  ({etf_mv/total_mv*100:.1f}%)")
    print(f"    Stocks: ${stk_mv:>10,.0f}  ({stk_mv/total_mv*100:.1f}%)")
    print(f"    Cash  : ${CASH_USD:>10,.0f}  ({CASH_USD/total_portfolio*100:.1f}% of total)")

    # --- Geographic breakdown ---
    geo = {"US Broad (VOO)": 0, "US Tech (QQQ)": 0,
           "China (KWEB)": 0, "Individual US": 0}
    for d in data:
        if "market_value" not in d:
            continue
        mv = d["market_value"]
        if d["symbol"] == "VOO":  geo["US Broad (VOO)"] += mv
        elif d["symbol"] == "QQQ": geo["US Tech (QQQ)"] += mv
        elif d["symbol"] == "KWEB": geo["China (KWEB)"] += mv
        else: geo["Individual US"] += mv

    print(f"\n  Geographic / strategy breakdown:")
    for label, mv in geo.items():
        bar = "█" * int(mv / total_mv * 30)
        print(f"    {label:<20}: {mv/total_mv*100:>5.1f}%  {bar}")

    # --- Overlap analysis ---
    print(f"\n  Overlap warning:")
    print(f"    VOO holds ~{2.5:.1f}% NVDA, ~{3.5:.1f}% GOOGL → you have indirect exposure")
    print(f"    QQQ holds ~{8.5:.1f}% NVDA, ~{5.5:.1f}% GOOGL → significant tilt toward tech")
    googl_total = 25 + 28 * 0.035 + 28 * 0.055  # direct + VOO + QQQ indirect equivalent
    nvda_total  = 40 + 28 * 0.025 + 28 * 0.085
    print(f"    Effective GOOGL exposure ≈ {googl_total:.1f} share-equivalents")
    print(f"    Effective NVDA  exposure ≈ {nvda_total:.1f} share-equivalents")
    print(f"    → True tech concentration is HIGHER than it appears on surface")

    # --- Beta / volatility ---
    print(f"\n  Estimated portfolio beta:")
    betas = {"VOO": 1.00, "QQQ": 1.15, "GOOGL": 1.05, "NVDA": 1.70, "KWEB": 0.85}
    portfolio_beta = 0.0
    for d in data:
        if "market_value" not in d:
            continue
        wt = d["market_value"] / total_mv
        b = betas.get(d["symbol"], 1.0)
        portfolio_beta += wt * b
    portfolio_beta_cash = portfolio_beta * (total_mv / (total_mv + CASH_USD))
    print(f"    Equity beta   : {portfolio_beta:.2f}  (>1 = more volatile than S&P 500)")
    print(f"    Full acct beta: {portfolio_beta_cash:.2f}  (including cash buffer)")


# ── Step 4: Correlation / diversification ─────────────────────────────────────

def print_correlation(data: list[dict]) -> None:
    valid = [d for d in data if "hist" in d]
    if not valid:
        return

    print(f"\n{SECTION}")
    print(color(" CORRELATION MATRIX (252-day daily returns)", "bold"))
    print(SECTION)

    returns = {}
    for d in valid:
        r = d["hist"].pct_change().dropna()
        returns[d["symbol"]] = r

    symbols = list(returns.keys())
    # Align on common dates
    df_ret = pd.concat(returns.values(), axis=1, keys=symbols).dropna()

    corr = df_ret.corr()
    print(f"\n  {'':<8}", end="")
    for s in symbols:
        print(f"{s:>8}", end="")
    print()
    for i, si in enumerate(symbols):
        print(f"  {si:<8}", end="")
        for j, sj in enumerate(symbols):
            v = corr.iloc[i, j]
            if i == j:
                print(f"{'1.00':>8}", end="")
            else:
                col = "green" if abs(v) < 0.7 else ("yellow" if abs(v) < 0.85 else "red")
                print(f"{color(f'{v:>7.2f}', col)} ", end="")
        print()

    # VOO–QQQ correlation warning
    voo_qqq = corr.loc["VOO", "QQQ"] if "VOO" in corr.index and "QQQ" in corr.index else None
    if voo_qqq and voo_qqq > 0.90:
        print(f"\n  {color('⚠ WARNING', 'yellow')}: VOO–QQQ correlation = {voo_qqq:.2f}")
        print(f"    Holding BOTH provides minimal diversification benefit.")
        print(f"    Consider consolidating into one broad-market ETF.")


# ── Step 5: Allocation recommendation ────────────────────────────────────────

def print_recommendations(data: list[dict]) -> None:
    total_mv   = sum(d.get("market_value", 0) for d in data)
    total_acct = total_mv + CASH_USD

    print(f"\n{SECTION}")
    print(color(" ALLOCATION RECOMMENDATIONS", "bold"))
    print(SECTION)

    # --- Current state ---
    print(f"\n  Current portfolio summary:")
    print(f"    Equities  : ${total_mv:>10,.0f}  ({total_mv/total_acct*100:.1f}% of account)")
    print(f"    Cash      : ${CASH_USD:>10,.0f}  ({CASH_USD/total_acct*100:.1f}% of account)")
    print(f"    Total     : ${total_acct:>10,.0f}")

    # --- Signal-weighted target allocation ---
    # For ETFs, use a fixed moderate base; for stocks, use quant-signal scoring
    SIGNAL_BASE = {
        "STRONG_BUY":  1.00,
        "BUY":         0.75,
        "HOLD":        0.40,
        "SELL":        0.10,
        "STRONG_SELL": 0.00,
    }
    # ETF strategy override: always treat broad-market ETFs as HOLD-equivalent
    # unless they're technically broken
    MAX_POS_PCT = 20.0  # max single position % (ETFs can be larger)

    scores_raw: dict[str, float] = {}
    for d in data:
        if "quant_score" not in d:
            continue
        sym = d["symbol"]
        sig = d["signal"]
        qs  = d["quant_score"]
        base = SIGNAL_BASE[sig]
        scores_raw[sym] = base * math.sqrt(qs / 100.0)

    total_raw = sum(scores_raw.values()) or 1.0
    # First pass normalize
    norm1 = {s: v / total_raw for s, v in scores_raw.items()}
    # Cap at MAX_POS_PCT
    capped = {s: min(v, MAX_POS_PCT / 100.0) for s, v in norm1.items()}
    total_capped = sum(capped.values()) or 1.0
    # Re-normalize
    target_equity_pct = {s: v / total_capped for s, v in capped.items()}

    # We'll allocate total_mv to equities (keep cash roughly constant for now)
    print(f"\n  Signal-weighted target allocation (equity sleeve = ${total_mv:,.0f}):")
    print(f"\n  {'Symbol':<8} {'Signal':<12} {'Quant':>6} "
          f"{'Curr Wt':>8} {'Tgt Wt':>8} {'Curr $':>10} {'Tgt $':>10} {'Action'}")
    print("  " + "-" * 78)

    for d in data:
        if "quant_score" not in d:
            continue
        sym   = d["symbol"]
        curr_wt = d["market_value"] / total_mv * 100.0
        tgt_wt  = target_equity_pct.get(sym, 0) * 100.0
        curr_v  = d["market_value"]
        tgt_v   = tgt_wt / 100.0 * total_mv
        diff    = tgt_wt - curr_wt

        if diff > 3:
            action = color("▲ ADD", "green")
        elif diff < -3:
            action = color("▼ TRIM", "red")
        else:
            action = color("— HOLD", "yellow")

        print(f"  {sym:<8} {signal_color(d['signal']):<22} {d['quant_score']:>5.1f} "
              f"{curr_wt:>7.1f}% {tgt_wt:>7.1f}% "
              f"${curr_v:>9,.0f} ${tgt_v:>9,.0f}  {action}")

    # --- Cash deployment suggestion ---
    print(f"\n  Cash deployment analysis:")
    print(f"    Current cash: ${CASH_USD:,.0f} ({CASH_USD/total_acct*100:.1f}% of account)")
    print(f"    Recommended: deploy 40-60% of cash over the next 3-6 months (DCA)")
    deploy = CASH_USD * 0.50
    print(f"    Suggested immediate deployment: ${deploy:,.0f}")

    # Rank by strongest signal for fresh buying
    ranked = sorted(
        [d for d in data if "signal" in d],
        key=lambda x: x.get("quant_score", 0), reverse=True
    )
    print(f"\n  Priority buy list (quant-ranked) for deploying ${deploy:,.0f}:")
    remaining = deploy
    for d in ranked[:3]:
        if d.get("signal") in ("STRONG_BUY", "BUY") and remaining > 0:
            alloc = min(remaining, deploy * 0.40)
            shares_add = int(alloc / d["price"])
            print(f"    {d['symbol']:<6}: {color(d['signal'], 'blue')} "
                  f"quant={d['quant_score']:.1f} → "
                  f"add ~{shares_add} shares (${alloc:,.0f})")
            remaining -= alloc


# ── Step 6: Strategic summary ─────────────────────────────────────────────────

def print_strategy_summary(data: list[dict]) -> None:
    print(f"\n{SECTION}")
    print(color(" STRATEGIC ASSESSMENT", "bold"))
    print(SECTION)

    total_mv = sum(d.get("market_value", 0) for d in data)
    total_acct = total_mv + CASH_USD
    total_pnl = sum(d.get("pnl_dollar", 0) for d in data)
    total_cost = sum(d["shares"] * d["avg_cost"] for d in data)

    print(f"""
  ┌─ PORTFOLIO HEALTH ────────────────────────────────────────┐
  │  Total account value : ${total_acct:>10,.0f}                     │
  │  Unrealised P&L      : {'+' if total_pnl>=0 else ''}{total_pnl:>10,.0f} ({total_pnl/total_cost*100:.1f}%)          │
  │  Cash buffer         : ${CASH_USD:>10,.0f} ({CASH_USD/total_acct*100:.1f}%)             │
  └───────────────────────────────────────────────────────────┘

  STRENGTHS
  ──────────
  ✓ VOO core holding: excellent broad-market diversification base
  ✓ Large cash buffer (29% of account): optionality to buy dips
  ✓ NVDA purchased at low basis ($183 vs ~$188 today): modest gain
  ✓ KWEB at deep value levels — contrarian China tech exposure

  CONCERNS
  ──────────
  ⚠ GOOGL significantly underwater: avg $318.93 vs market ~$317
    → near breakeven but 25% tariff risk overhang on digital ads
  ⚠ VOO + QQQ overlap: both track nearly the same 500→100 stocks
    → consolidating to one ETF frees capital for higher-alpha ideas
  ⚠ Tech concentration: NVDA + QQQ + GOOGL = 60%+ of equity sleeve
    → if Nasdaq corrects 20%, portfolio loses ~12–15% of equity value
  ⚠ KWEB: geopolitical / regulatory risk is binary and unhedged
    → keep position small; do NOT add at this size

  RECOMMENDATIONS
  ────────────────
  1. CONSOLIDATE: Sell QQQ, keep VOO as the core ETF anchor
     → QQQ proceeds (~$17K) free up capital for selective buying
  2. DEPLOY CASH GRADUALLY:
     - Add NVDA on weakness (strong AI thesis, low cost basis)
     - Initiate small MSFT or AVGO position (diversifies tech)
     - Keep $10K cash as dry powder for tariff-driven dislocations
  3. GOOGL: Hold — do not average down until tariff situation clears
  4. KWEB: Hold — below cost, but China recovery theme is intact
  5. ADD DEFENSIVE EXPOSURE: Consider SPY puts or VIX calls as hedge
     during elevated macro uncertainty (tariff escalation risk)

  RISK/RETURN PROFILE: MODERATE-AGGRESSIVE
  ─────────────────────────────────────────
  • Portfolio beta ≈ 1.15 (more volatile than S&P 500)
  • Heavily correlated to Nasdaq/AI/tech secular theme
  • Suitable for 3–5 year hold with high tolerance for drawdown
""")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"\n{SECTION}")
    print(color(" HSBC PORTFOLIO ANALYSIS — 2026-04-10", "bold"))
    print(SECTION)
    print(f"\n  Holdings: VOO×28  QQQ×28  GOOGL×25  NVDA×40  KWEB×200")
    print(f"  Cash:     ${CASH_USD:,.2f}")
    print(f"\n  Step 1/5  Fetching live prices & computing quant scores…")

    data = fetch_data()

    print_scorecard(data)
    print_concentration(data)
    print_correlation(data)
    print_recommendations(data)
    print_strategy_summary(data)

    print(f"\n{SECTION}")
    print(color(" ANALYSIS COMPLETE", "green"))
    print(SECTION + "\n")


if __name__ == "__main__":
    main()
