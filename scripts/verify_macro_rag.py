"""One-off verification run for the Macro-RAG feature.

Loads `data/current_positions.json`, derives cost_dd + PositionContext per row,
pre-fetches the Macro-RAG briefing ONCE, then runs `enrich_batch` across all
held positions. Per-ticker output highlights macro citations in the
RiskManager reasoning and ChiefStrategist decision fields so we can confirm
Step 0.5 / stress-scaling rules are firing as designed.

Run:
    python -u scripts/verify_macro_rag.py 2>&1 | tee logs/verify_macro_rag.log
"""

from __future__ import annotations

import json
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
from scripts.llm_enrichment import build_enrichment_config, enrich_batch, reset_pipeline  # noqa: E402


def _cost_dd_state(cost_dd: float | None) -> str:
    if cost_dd is None:
        return "EXISTING_FLAT"
    if cost_dd >= 0.05:
        return "EXISTING_PROFIT"
    if cost_dd <= -0.05:
        return "EXISTING_LOSS"
    return "EXISTING_FLAT"


def _fetch_current_price(symbol: str) -> float | None:
    try:
        import yfinance as yf
        hist = yf.Ticker(symbol).history(period="5d", auto_adjust=False)
        if hist is None or hist.empty or "Close" not in hist.columns:
            return None
        return float(hist["Close"].dropna().iloc[-1])
    except Exception as e:
        print(f"  [warn] price fetch failed for {symbol}: {e}")
        return None


def _load_positions() -> list[dict]:
    path = PROJECT_ROOT / "data" / "current_positions.json"
    with path.open() as f:
        return json.load(f)


def _build_requests(positions: list[dict]) -> list[tuple[str, str, PositionContext]]:
    reqs = []
    for row in positions:
        sym = row["symbol"]
        avg_cost = float(row["avg_cost"])
        price = _fetch_current_price(sym) or avg_cost
        cost_dd = (price - avg_cost) / avg_cost
        state = _cost_dd_state(cost_dd)
        pc = PositionContext(
            state=state,
            tier=row.get("tier", "core"),
            shares=float(row["shares"]),
            avg_cost=avg_cost,
            cost_dd=cost_dd,
            current_pct_of_nav=None,
            entry_date=row.get("entry_date"),
        )
        print(f"  {sym:<6}  price=${price:8.2f}  avg=${avg_cost:8.2f}  "
              f"cost_dd={cost_dd:+.2%}  state={state}")
        reqs.append((sym, row.get("note", sym), pc))
    return reqs


# ----------------------------------------------------------------------
# Output formatting — highlight macro citations in agent reasoning
# ----------------------------------------------------------------------

_MACRO_PATTERNS = re.compile(
    r"\b(VIX|stress|macro|curve|inver[st]|systemic|10Y2Y|DGS10|DGS2|VETO|headwind)\b",
    re.IGNORECASE,
)


def _macro_hits(text: str | None) -> list[str]:
    if not text:
        return []
    seen = []
    for m in _MACRO_PATTERNS.finditer(text):
        token = m.group(0).lower()
        if token not in seen:
            seen.append(token)
    return seen


def _fmt(rec) -> str:
    r = rec.risk_assessment
    risk_hits = _macro_hits(r.reasoning)
    risk_risks_hits = _macro_hits(" ".join(r.key_risks or []))

    strat_text = " ".join(filter(None, [
        rec.technical_summary, rec.fundamental_summary, rec.sentiment_summary,
        rec.conflict_reason or "",
        " ".join(rec.catalysts or []),
    ]))
    strat_hits = _macro_hits(strat_text)

    lines = [
        f"  signal        : {rec.signal.value}  (conf {rec.confidence:.0%})",
        f"  action_advice : {rec.action_advice}",
        f"  conflict      : {rec.conflict_with_quant}  reason={rec.conflict_reason or '-'}",
        f"  risk_level    : {r.risk_level}  max_pos={r.max_position_pct}%  "
        f"stop={r.stop_loss_pct}%  R/R={r.risk_reward_ratio}",
        f"  risk reasons  : {', '.join(r.key_risks) if r.key_risks else '-'}",
        f"  risk macro-hits     : {risk_hits + risk_risks_hits or ['none']}",
        f"  strategist macro-hits: {strat_hits or ['none']}",
        f"  risk reasoning (excerpt):",
        f"    {(r.reasoning or '')[:400]}",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quiet down noisy third parties
    for name in ("yfinance", "urllib3", "openai", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)

    # Silence benign yfinance 404/401 ERRORs (ETF fundamentals, crumb retry)
    from src.logging_filters import install_benign_yfinance_suppressor
    install_benign_yfinance_suppressor()

    print("=" * 78)
    print("Macro-RAG verification run — all held positions")
    print("=" * 78)
    print(f"FRED_API_KEY set  : {bool(os.getenv('FRED_API_KEY'))}")
    print(f"NEWS_API_KEY set  : {bool(os.getenv('NEWS_API_KEY'))}")
    print(f"FMP_API_KEY set   : {bool(os.getenv('FMP_API_KEY'))}")
    print()

    positions = _load_positions()
    print(f"Loaded {len(positions)} held positions:")
    requests = _build_requests(positions)
    print()

    # Pre-fetch briefing ONCE so we can show the operator exactly what the
    # strategist + risk agents will see. enrich_batch shares the singleton
    # pipeline, so the cache is reused — zero redundant fetches.
    reset_pipeline()
    from scripts.llm_enrichment import _singleton_pipeline
    pipeline = _singleton_pipeline(build_enrichment_config())
    briefing = pipeline._get_macro_briefing()
    ctx = pipeline._cached_macro_context

    print("=" * 78)
    print("DAILY MACRO BRIEFING (rendered payload that will be injected into prompts)")
    print("=" * 78)
    if briefing:
        print(briefing)
        print(f"[stress_level={ctx.stress_level}, data_quality={ctx.data_quality}, "
              f"reasons={ctx.stress_reasons}]")
    else:
        print("(briefing empty — macro fetcher unavailable)")
    print()

    print("=" * 78)
    print(f"Running enrich_batch for {len(requests)} tickers (max_workers=4)…")
    print("=" * 78)
    results = enrich_batch(requests, max_workers=4)

    print()
    print("=" * 78)
    print("Per-ticker results")
    print("=" * 78)
    for sym, _, _ in requests:
        print()
        print(f"--- {sym} ---")
        rec = results.get(sym)
        if rec is None:
            print("  (enrichment failed — see logs above)")
            continue
        print(_fmt(rec))

    # Aggregate — how many results cite macro?
    with_risk_hits = sum(
        1 for r in results.values()
        if _macro_hits(r.risk_assessment.reasoning or "")
        or _macro_hits(" ".join(r.risk_assessment.key_risks or []))
    )
    with_strat_hits = sum(
        1 for r in results.values()
        if _macro_hits(" ".join(filter(None, [
            r.technical_summary, r.fundamental_summary, r.sentiment_summary,
            r.conflict_reason or "", " ".join(r.catalysts or []),
        ])))
    )

    print()
    print("=" * 78)
    print(f"Summary: {len(results)}/{len(requests)} tickers analysed")
    print(f"  RiskManager reasoning citing macro terms  : {with_risk_hits}/{len(results)}")
    print(f"  ChiefStrategist output citing macro terms : {with_strat_hits}/{len(results)}")
    print("=" * 78)
    return 0 if len(results) == len(requests) else 1


if __name__ == "__main__":
    sys.exit(main())
