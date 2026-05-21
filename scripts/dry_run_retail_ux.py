"""Single-ticker dry-run for the retail-UX redesign.

Runs `enrich_single` for one symbol, then renders the Feishu section the
operator would see. Purpose: eyeball the new strategist output (plain-language
beginner_advice + divergence_note) before committing a full 12-ticker cron run.

Usage:
    python scripts/dry_run_retail_ux.py USO
    python scripts/dry_run_retail_ux.py NVDA
"""
from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

import pandas as pd  # noqa: E402

from src.data.models import PositionContext  # noqa: E402
from src.logging_filters import install_benign_yfinance_suppressor  # noqa: E402
from scripts.daily_portfolio_signal import (  # noqa: E402
    DailySignal, MarketRegime, PositionAction, FactorScore,
)
from scripts.feishu_card import build_section_2_positions  # noqa: E402
from scripts.llm_enrichment import (  # noqa: E402
    build_enrichment_config, enrich_single, reset_pipeline,
)
from scripts.quant_llm_conflict import detect  # noqa: E402


BANNED_TERMS = [
    # Technical indicators
    "MACD", "EMA", "SMA", "RSI", "ATR", "布林带", "KDJ", "均线", "乖离率",
    "背离", "金叉", "死叉",
    # Valuation
    "PEG", "PE ", "P/E", "PB", "P/B", "DCF", "NAV", "市销率", "市盈率", "市净率",
    # Risk
    "Beta", "β", "Sharpe", "drawdown", "回撤", "R/R", "VaR",
    # Macro
    "收益率曲线", "息差", "基点", "久期", "YoY", "QoQ",
    # Operational
    "分批", "网格", "DCA", "止损线", "仓位管理", "对冲",
]


def _jargon_hits(text: str | None) -> list[str]:
    if not text:
        return []
    hits = []
    for term in BANNED_TERMS:
        if re.search(re.escape(term), text, re.IGNORECASE):
            hits.append(term)
    return hits


def _build_fake_regime() -> MarketRegime:
    return MarketRegime(
        spy_price=580, spy_52w_high=610, spy_dd=-0.05,
        regime="NORMAL", size_multiplier=1.0,
        advice="大盘平稳运行,按正常仓位执行。",
    )


def _build_fake_action(sym: str, price: float, action: str) -> PositionAction:
    # Minimal synthetic factor so the card renders; real factors come from scanner
    factor = FactorScore(
        momentum_3m=70, trend_200d=65, pullback=60, rsi_14=55, composite=65,
    )
    return PositionAction(
        symbol=sym, current_price=price, shares=0, avg_cost=None,
        market_value=0.0, cost_dd=None, peak_dd=None,
        factor_score=factor, action=action,
        reason=f"量化评分达标,建议 {action}", note="dry-run", tier="core",
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in ("yfinance", "urllib3", "openai", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)
    install_benign_yfinance_suppressor()

    symbol = sys.argv[1].upper() if len(sys.argv) > 1 else "USO"

    # Build a PositionContext that triggers the ADD-vs-LLM-HOLD divergence
    # scenario — the most interesting retail-UX test case.
    pc = PositionContext(
        state="NEW_ENTRY",
        tier="core",
        shares=0.0,
        avg_cost=None,
        cost_dd=None,
        current_pct_of_nav=None,
        entry_date=None,
    )

    print("=" * 78)
    print(f"Retail-UX dry run — {symbol}")
    print("=" * 78)
    print(f"FRED_API_KEY set  : {bool(os.getenv('FRED_API_KEY'))}")
    print(f"DEEPSEEK_API_KEY  : {bool(os.getenv('DEEPSEEK_API_KEY'))}")
    print()

    reset_pipeline()
    rec = enrich_single(
        symbol=symbol, company_name=symbol, position_context=pc,
    )

    # ── Raw strategist output ───────────────────────────────────────────────
    print()
    print("=" * 78)
    print("STRATEGIST OUTPUT (raw fields)")
    print("=" * 78)
    print(f"  signal            : {rec.signal.value}  (conf {rec.confidence:.0%})")
    print(f"  action_advice     : {rec.action_advice}")
    print(f"  price_target      : ${rec.price_target_low or '—'} – ${rec.price_target_high or '—'}")
    print(f"  conflict_with_quant: {rec.conflict_with_quant}")
    print(f"  conflict_reason   : {rec.conflict_reason or '—'}")
    print()
    print("  💬 beginner_advice:")
    print(f"     {rec.beginner_advice or '(NOT SET)'}")
    print()
    print("  💡 divergence_note:")
    print(f"     {rec.divergence_note or '(not populated — no divergence)'}")
    print()

    # ── Banned-term audit ───────────────────────────────────────────────────
    print("=" * 78)
    print("BANNED-TERM AUDIT (beginner_advice + divergence_note)")
    print("=" * 78)
    ba_hits = _jargon_hits(rec.beginner_advice)
    dn_hits = _jargon_hits(rec.divergence_note)
    if not ba_hits and not dn_hits:
        print("  ✅ CLEAN — no banned technical jargon detected")
    else:
        print(f"  ⚠️ beginner_advice hits : {ba_hits or 'none'}")
        print(f"  ⚠️ divergence_note hits : {dn_hits or 'none'}")
    print()

    # ── Simulated Feishu card row ───────────────────────────────────────────
    print("=" * 78)
    print("FEISHU CARD PREVIEW (Section 2 — 持仓个股分析)")
    print("=" * 78)
    action = _build_fake_action(symbol, rec.current_price, action="ADD")
    signal = DailySignal(
        as_of=pd.Timestamp("2026-04-22"), regime=_build_fake_regime(),
        actions=[action], n_positions=1,
        n_stop_loss=0, n_take_profit=0, n_add=1, n_hold=0,
        total_market_value=0.0, total_cost_basis=0.0,
    )
    conflicts = {symbol: detect("ADD", rec)}
    card_section = build_section_2_positions(signal, {symbol: rec}, conflicts)
    print(card_section)
    print()
    print("=" * 78)
    print(f"Conflict verdict: {conflicts[symbol].winner} — "
          f"final={conflicts[symbol].final_action}, "
          f"level={conflicts[symbol].conflict_level}")
    print("=" * 78)

    # Exit code: 0 if clean, 1 if jargon detected (so this can gate CI in the future)
    return 0 if not (ba_hits or dn_hits) else 1


if __name__ == "__main__":
    sys.exit(main())
