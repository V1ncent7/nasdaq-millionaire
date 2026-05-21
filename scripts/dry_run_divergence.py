"""Synthetic-conflict dry run — verify the strategist produces divergence_note.

Why this exists: `dry_run_retail_ux.py` runs a real single-ticker analysis.
In most real runs the quant-vs-LLM disagreement gate (bullish-vs-bearish only)
does NOT fire, so the strategist legitimately leaves divergence_note empty —
there was no disagreement to explain.

To validate the Step 9 prompt change (system.md + zh_suffix.md), we need to
FORCE a disagreement into the strategist's context and check that the LLM:
  (a) sets conflict_with_quant=True
  (b) populates divergence_note with plain-language, jargon-free copy
  (c) the copy mentions "底层算法" / "监测" (retail-friendly anchor phrases)

Approach: monkey-patch `_check_quant_llm_alignment` on the pipeline to
always return a crafted alert, then run enrich_single on NVDA.

Usage:
    python scripts/dry_run_divergence.py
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

from src.data.models import PositionContext  # noqa: E402
from src.logging_filters import install_benign_yfinance_suppressor  # noqa: E402
from scripts.llm_enrichment import (  # noqa: E402
    build_enrichment_config, enrich_single, reset_pipeline, _singleton_pipeline,
)


BANNED_TERMS = [
    "MACD", "EMA", "SMA", "RSI", "ATR", "布林带", "KDJ", "均线", "乖离率",
    "背离", "金叉", "死叉",
    "PEG", "PE ", "P/E", "PB", "P/B", "DCF", "NAV", "市销率", "市盈率",
    "Beta", "β", "Sharpe", "drawdown", "回撤", "R/R", "VaR",
    "收益率曲线", "息差", "基点", "久期", "YoY", "QoQ",
    "分批", "网格", "DCA", "止损线", "仓位管理", "对冲",
    "量化评分", "quant score", "overall score",
]


def _jargon_hits(text: str | None) -> list[str]:
    if not text:
        return []
    hits = []
    for term in BANNED_TERMS:
        if re.search(re.escape(term), text, re.IGNORECASE):
            hits.append(term)
    return hits


def _synthetic_disagreement_alert(self, bundle, results):
    """Force a MAJOR disagreement alert into every strategist context.

    The text mimics what `_check_quant_llm_alignment` would produce for a
    bull-vs-bear polarity conflict — giving the strategist a legitimate
    opportunity to set conflict_with_quant=True and populate divergence_note.
    """
    return (
        "\n\n--- QUANT-LLM DISAGREEMENT ALERT ---\n"
        "The following major disagreements between quantitative scores and LLM "
        "agents were detected. You MUST explicitly address each disagreement and "
        "explain which side you agree with and why:\n"
        f"• MAJOR DISAGREEMENT: Quant score 78 suggests STRONG_BUY, "
        f"but fundamental analyst says SELL (72%). Reason: Valuation extended "
        f"at current multiples; near-term earnings deceleration risk from "
        f"guidance cut in the sector; institutional selling accelerated."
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

    symbol = sys.argv[1].upper() if len(sys.argv) > 1 else "NVDA"

    pc = PositionContext(
        state="EXISTING_PROFIT", tier="core",
        shares=10.0, avg_cost=150.0, cost_dd=0.15,
        current_pct_of_nav=0.03, entry_date="2026-01-10",
    )

    print("=" * 78)
    print(f"Synthetic divergence dry-run — {symbol}")
    print("=" * 78)
    print(f"DEEPSEEK_API_KEY set: {bool(os.getenv('DEEPSEEK_API_KEY'))}")
    print()

    # Monkey-patch the alignment check BEFORE the pipeline is built.
    reset_pipeline()
    pipeline = _singleton_pipeline(build_enrichment_config())
    from src.pipeline import AnalysisPipeline
    pipeline._check_quant_llm_alignment = (
        lambda bundle, results, _self=pipeline: _synthetic_disagreement_alert(_self, bundle, results)
    )
    print("Injected synthetic QUANT-LLM DISAGREEMENT ALERT into strategist context.")
    print()

    rec = enrich_single(
        symbol=symbol, company_name=symbol, position_context=pc,
        pipeline=pipeline,
    )

    print()
    print("=" * 78)
    print("STRATEGIST OUTPUT (raw fields)")
    print("=" * 78)
    print(f"  signal              : {rec.signal.value}  (conf {rec.confidence:.0%})")
    print(f"  action_advice       : {rec.action_advice}")
    print(f"  conflict_with_quant : {rec.conflict_with_quant}")
    print(f"  conflict_reason     : {rec.conflict_reason or '—'}")
    print()
    print("  💬 beginner_advice:")
    print(f"     {rec.beginner_advice or '(NOT SET)'}")
    print()
    print("  💡 divergence_note:")
    print(f"     {rec.divergence_note or '(NOT SET — Step 9 prompt failed!)'}")
    print()

    # ── Audits ──
    print("=" * 78)
    print("AUDIT RESULTS")
    print("=" * 78)

    ok = True

    # 1. conflict_with_quant should be True given the injected alert
    if rec.conflict_with_quant:
        print("  ✅ conflict_with_quant = True (LLM recognized the disagreement)")
    else:
        print("  ❌ conflict_with_quant = False (LLM ignored the alert)")
        ok = False

    # 2. divergence_note MUST be populated
    if rec.divergence_note:
        print(f"  ✅ divergence_note populated ({len(rec.divergence_note)} chars)")
    else:
        print("  ❌ divergence_note EMPTY — Step 9 prompt didn't trigger")
        ok = False

    # 3. divergence_note MUST be jargon-free
    dn_hits = _jargon_hits(rec.divergence_note)
    ba_hits = _jargon_hits(rec.beginner_advice)
    if not dn_hits and not ba_hits:
        print("  ✅ Banned-term audit CLEAN (beginner_advice + divergence_note)")
    else:
        print(f"  ❌ beginner_advice jargon : {ba_hits or 'none'}")
        print(f"  ❌ divergence_note jargon : {dn_hits or 'none'}")
        ok = False

    # 4. divergence_note should use retail-friendly anchor phrases
    if rec.divergence_note:
        anchors = ["底层算法", "机器", "监测", "系统", "算法"]
        found = [a for a in anchors if a in rec.divergence_note]
        if found:
            print(f"  ✅ Retail anchor phrase present: {found}")
        else:
            print(f"  ⚠️  No retail anchor phrase (looked for {anchors})")
            # Non-blocking — LLM might phrase it differently

    print()
    print("=" * 78)
    print(f"OVERALL: {'✅ PASS — Step 9 prompt is working' if ok else '❌ FAIL — see above'}")
    print("=" * 78)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
