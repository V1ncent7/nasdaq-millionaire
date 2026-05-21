"""LLM enrichment for daily portfolio + candidate analysis.

Wraps AnalysisPipeline with a trimmed config so only the high-signal path runs:

  KEPT:
    - Core 4 agents: Technical, Fundamental, Sentiment, Strategist
    - Single Risk Agent (not the 4-call RiskDebateManager)
    - Financials enrichment (balance sheet / cash flow — fast, cost-free)
    - Quant scores + market regime + signal dynamics + cross-asset + event risk

  SKIPPED:
    - Bull/Bear debate         (~7 LLM calls, no actionable numbers)
    - Philosophy agents        (~5 LLM calls, useful for research not daily ops)
    - Risk debate (3-way)      (~4 LLM calls, single Risk Agent covers it)
    - Institutional fetcher    (quarterly-changing data, slow)
    - Analyst intel fetcher    (low-frequency, slow)
    - Options fetcher          (slow, only marginal value for spot trades)
    - Sector comparison        (redundant with Fundamental Analyst)
    - Chart generation         (we push text to Feishu, not images)

Net effect for 12 tickers/day:
    Full config : ~240 LLM calls, 15-20 min, ~$3-4/run
    This module :  ~48 LLM calls,  5-6 min, ~$0.30/run
"""
from __future__ import annotations

import copy
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import yaml

from src.data.models import FinalRecommendation, PositionContext
from src.pipeline import AnalysisPipeline

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def build_enrichment_config(base_config: Optional[dict] = None) -> dict:
    """Return a deep-copied config with all non-essential LLM groups disabled.

    Rule of thumb: every LLM call MUST produce a signal that drives today's
    buy / sell / trim decision. Everything else is pruned.
    """
    if base_config is None:
        if not CONFIG_PATH.exists():
            raise FileNotFoundError(f"Config not found: {CONFIG_PATH}")
        with CONFIG_PATH.open(encoding="utf-8") as f:
            base_config = yaml.safe_load(f) or {}

    cfg = copy.deepcopy(base_config)

    # Force Chinese output for Feishu card readability regardless of repo default.
    cfg["language"] = "zh"

    # Disable LLM-heavy debate / philosophy / risk debate groups.
    cfg.setdefault("debate", {})["enabled"] = False
    cfg.setdefault("philosophy", {})["enabled"] = False
    cfg.setdefault("risk_debate", {})["enabled"] = False

    # Disable slow enrichment fetchers. Keep financials (balance-sheet/CF are cheap + high-value).
    enrichment = cfg.setdefault("enrichment", {})
    enrichment["financials"] = True
    enrichment["institutional"] = False
    enrichment["analyst_intelligence"] = False
    enrichment["options"] = False

    # Disable sector comparison (redundant with Fundamental Analyst) and charts (we push text).
    cfg.setdefault("sector", {})["enabled"] = False
    cfg.setdefault("charts", {})["enabled"] = False

    # Keep ML + signal dynamics + cross-asset + event risk — these are cheap calculations
    # providing cross-sectional ranking, not extra LLM calls.

    return cfg


def _singleton_pipeline(config: Optional[dict] = None) -> AnalysisPipeline:
    """Return a cached AnalysisPipeline so LLM clients / fetchers are reused."""
    global _PIPELINE_CACHE
    if "_PIPELINE_CACHE" not in globals():
        _PIPELINE_CACHE = None  # type: ignore
    if _PIPELINE_CACHE is None:
        _PIPELINE_CACHE = AnalysisPipeline(config or build_enrichment_config())  # type: ignore
    return _PIPELINE_CACHE  # type: ignore


def reset_pipeline() -> None:
    """Clear the singleton — used by tests and by CLI callers between runs."""
    global _PIPELINE_CACHE
    _PIPELINE_CACHE = None  # type: ignore


def enrich_single(
    symbol: str,
    company_name: str = "",
    position_context: Optional[PositionContext] = None,
    pipeline: Optional[AnalysisPipeline] = None,
) -> FinalRecommendation:
    """Run the trimmed-config LLM analysis for one ticker.

    If `pipeline` is None the singleton is used. `position_context` is passed
    through so agents tailor advice (NEW_ENTRY vs EXISTING_*).
    """
    p = pipeline or _singleton_pipeline()
    return p.analyze_stock(
        symbol=symbol,
        company_name=company_name or symbol,
        on_progress=None,
        position_context=position_context,
    )


def enrich_batch(
    requests: list[tuple[str, str, Optional[PositionContext]]],
    max_workers: int = 4,
) -> dict[str, FinalRecommendation]:
    """Run enrichment for tickers in parallel (default 4 workers).

    `requests` is a list of `(symbol, company_name, position_context)` tuples.
    Returns a `{symbol: FinalRecommendation}` dict; tickers that raise are
    logged and skipped (never raise out of this function).

    Each ticker internally fans out to 4 analyst LLM calls + 1 strategist call.
    With `max_workers=4` the steady-state concurrent request count on the
    provider is ≈ 4 (analysts run sequentially inside a ticker); the
    deepseek-reasoner endpoint handles this comfortably, versus the volcengine
    ArkAPI endpoint which choked at the same load. Drop to 1 only when the
    upstream is flaky.
    """
    pipeline = _singleton_pipeline()
    results: dict[str, FinalRecommendation] = {}
    if not requests:
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(enrich_single, sym, name, pc, pipeline): sym
            for sym, name, pc in requests
        }
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                results[symbol] = future.result()
                rec = results[symbol]
                logger.info(
                    "LLM %s: %s (conf %.0f%%) action=%s",
                    symbol, rec.signal.value, rec.confidence * 100, rec.action_advice or "n/a",
                )
            except Exception as e:
                logger.error("LLM enrichment failed for %s: %s", symbol, e)

    return results
