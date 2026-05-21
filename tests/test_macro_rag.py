"""Tests for the Macro-RAG layer (fetcher + briefing builder + pipeline wiring).

Every test mocks `MacroDataFetcher` so the suite never touches the network
(FRED / yfinance / NewsAPI / FMP).
"""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from src.data.macro import MacroDataFetcher
from src.data.models import MacroContext, MacroHeadline, MacroSeries
from src.rag.context_builder import build_macro_briefing


# ---------------------------------------------------------------------------
# build_macro_briefing — output shape across stress levels
# ---------------------------------------------------------------------------

def _ctx(stress: str, **overrides) -> MacroContext:
    base = dict(
        vix=MacroSeries(name="VIX", current=22.4, prior_30d=18.0,
                        change_30d_abs=4.4, change_30d_pct=0.244,
                        trend="rising", source="yfinance"),
        dgs10=MacroSeries(name="DGS10", current=4.27, prior_30d=4.30,
                          change_30d_abs=-0.03, change_30d_pct=-0.007,
                          trend="flat", source="yfinance"),
        stress_level=stress,
        stress_reasons=["VIX 22.4 ≥ 20 (elevated fear)"] if stress != "NORMAL" else [],
        data_quality="partial",
        fetched_at=datetime(2026, 4, 20, 18, 30),
    )
    base.update(overrides)
    return MacroContext(**base)


def test_briefing_returns_empty_for_none_and_empty_context():
    assert build_macro_briefing(None) == ""
    assert build_macro_briefing(MacroContext(data_quality="empty")) == ""


def test_briefing_normal_omits_reasons_bullets():
    out = build_macro_briefing(_ctx("NORMAL"))
    assert "✅" in out and "NORMAL" in out
    # No bulleted reasons under NORMAL stress (empty stress_reasons)
    assert "- VIX" not in out
    assert "| VIX | 22.40" in out  # indicator table still present


def test_briefing_elevated_includes_reasons_and_warning_emoji():
    out = build_macro_briefing(_ctx("ELEVATED"))
    assert "⚠️" in out
    assert "ELEVATED" in out
    assert "- VIX 22.4 ≥ 20 (elevated fear)" in out


def test_briefing_high_includes_defensive_directive():
    out = build_macro_briefing(_ctx("HIGH",
        stress_reasons=["VIX 32.1 ≥ 30 (panic territory)",
                        "10Y2Y spread -0.62pp — curve inverted"]))
    assert "🚨" in out
    assert "HIGH" in out
    assert "defensive posture required" in out
    assert "curve inverted" in out


def test_briefing_skips_indicators_without_current_value():
    ctx = _ctx("NORMAL",
               dgs2=MacroSeries(name="DGS2"),  # no current → should be skipped
               spread_10y2y=None)
    out = build_macro_briefing(ctx)
    assert "DGS2" not in out
    assert "10Y2Y spread" not in out
    # VIX + DGS10 still present
    assert "| VIX " in out and "| DGS10" in out


def test_briefing_headlines_numbered_and_bolded():
    ctx = _ctx("NORMAL",
               headlines=[
                   MacroHeadline(title="Fed signals extended hold", source="Reuters"),
                   MacroHeadline(title="Credit spreads widen", source="Bloomberg"),
               ])
    out = build_macro_briefing(ctx)
    assert "1. **Fed signals extended hold**" in out
    assert "_Reuters_" in out
    assert "2. **Credit spreads widen**" in out


def test_briefing_headlines_respect_max_limit():
    headlines = [MacroHeadline(title=f"H{i}") for i in range(10)]
    ctx = _ctx("NORMAL", headlines=headlines)
    out = build_macro_briefing(ctx, max_headlines=3)
    assert "1. **H0**" in out and "3. **H2**" in out
    assert "4. **H3**" not in out


# ---------------------------------------------------------------------------
# MacroDataFetcher — graceful degradation when no clients / no keys
# ---------------------------------------------------------------------------

def test_fetcher_without_fred_or_news_keys_returns_partial_context(monkeypatch):
    """No API keys → yfinance primary still tried; _fetch functions are mocked
    to return None so we validate the empty-case path without network I/O."""
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    monkeypatch.delenv("FMP_API_KEY", raising=False)

    with patch("src.data.macro._fetch_yfinance_series", return_value=None):
        fetcher = MacroDataFetcher()
        ctx = fetcher.fetch_macro_context()

    assert isinstance(ctx, MacroContext)
    assert ctx.data_quality == "empty"
    assert ctx.stress_level == "NORMAL"
    assert ctx.vix is None and ctx.dgs10 is None


def test_fetcher_classifies_high_stress_from_elevated_vix(monkeypatch):
    """VIX ≥ 30 should yield stress_level=HIGH with a cited reason."""
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    monkeypatch.delenv("FMP_API_KEY", raising=False)

    # 22-bar series with VIX currently 32 and prior ~18 (stress + rising trend)
    vix_series = [18.0] * 21 + [32.0]
    tnx_series = [4.30] * 21 + [4.27]

    def fake_yf(ticker):
        if ticker == "^VIX":
            return vix_series
        if ticker == "^TNX":
            return tnx_series
        return None

    with patch("src.data.macro._fetch_yfinance_series", side_effect=fake_yf):
        ctx = MacroDataFetcher().fetch_macro_context()

    assert ctx.stress_level == "HIGH"
    assert ctx.vix.current == 32.0
    assert any("VIX 32.0 ≥ 30" in r for r in ctx.stress_reasons)


def test_fetcher_classifies_elevated_from_inverted_curve(monkeypatch):
    """Positive VIX but inverted curve → ELEVATED (moderate inversion, <0.5pp)."""
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    monkeypatch.delenv("FMP_API_KEY", raising=False)

    # VIX calm at 15, but 10Y (4.10) < 2Y (4.30) → spread = -0.20pp
    vix_series = [15.0] * 22
    tnx_series = [4.10] * 22  # DGS10 = 4.10

    def fake_yf(ticker):
        if ticker == "^VIX":
            return vix_series
        if ticker == "^TNX":
            return tnx_series
        return None

    # Fake FRED client that returns DGS2 = 4.30 (so spread = -0.20)
    fake_client = MagicMock()

    def fake_get_series(series_id, observation_start=None):
        import pandas as pd
        if series_id == "DGS2":
            return pd.Series([4.30] * 22)
        return pd.Series(dtype=float)

    fake_client.get_series.side_effect = fake_get_series
    with patch("src.data.macro._fetch_yfinance_series", side_effect=fake_yf):
        fetcher = MacroDataFetcher()
        fetcher.client = fake_client  # inject post-construction
        ctx = fetcher.fetch_macro_context()

    assert ctx.spread_10y2y is not None
    assert ctx.spread_10y2y.current == pytest.approx(-0.2, abs=1e-6)
    assert ctx.stress_level == "ELEVATED"
    assert any("curve inverted" in r for r in ctx.stress_reasons)


# ---------------------------------------------------------------------------
# AnalysisPipeline._get_macro_briefing — fetch-once caching
# ---------------------------------------------------------------------------

class _StubPipeline:
    """Minimal object wearing the pipeline's attributes needed for caching test.

    Lets us exercise `_get_macro_briefing` without constructing the full
    AnalysisPipeline (which would pull in LLM clients, Feishu, etc.).
    """
    def __init__(self, fetcher):
        import threading
        self.macro_fetcher = fetcher
        self._cached_macro_briefing = None
        self._cached_macro_context = None
        self._macro_briefing_lock = threading.Lock()

    # Bind the real method so we test the actual implementation
    from src.pipeline import AnalysisPipeline as _AP
    _get_macro_briefing = _AP._get_macro_briefing


def test_pipeline_macro_briefing_fetched_once_and_cached():
    fetcher = MagicMock()
    fetcher.fetch_macro_context.return_value = _ctx("HIGH",
        stress_reasons=["VIX 32.1 ≥ 30 (panic territory)"])

    stub = _StubPipeline(fetcher)
    b1 = stub._get_macro_briefing()
    b2 = stub._get_macro_briefing()
    b3 = stub._get_macro_briefing()

    assert b1 == b2 == b3
    assert "HIGH" in b1
    # Crucial: one I/O call, not three
    assert fetcher.fetch_macro_context.call_count == 1


def test_pipeline_macro_briefing_empty_when_fetcher_disabled():
    stub = _StubPipeline(fetcher=None)
    assert stub._get_macro_briefing() == ""


def test_pipeline_macro_briefing_empty_on_fetcher_exception():
    fetcher = MagicMock()
    fetcher.fetch_macro_context.side_effect = RuntimeError("network down")

    stub = _StubPipeline(fetcher)
    assert stub._get_macro_briefing() == ""


def test_pipeline_macro_briefing_thread_safe_under_concurrency():
    """Regression test for the cache race fixed in 32b8855 follow-up.

    Before the fix: 8 concurrent callers each saw `_cached_macro_briefing is
    None` and each called `fetch_macro_context` — ~8 real FRED + yfinance
    fetches per pipeline lifetime on a 4-worker ThreadPoolExecutor run.

    After the fix: double-checked locking ensures exactly ONE fetch regardless
    of concurrency; the remaining callers block on the lock, see the
    populated cache, and return immediately.
    """
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time

    fetcher = MagicMock()
    fetch_started = threading.Event()

    def slow_fetch():
        # Block long enough that all 8 workers enter _get_macro_briefing
        # while the first one is inside fetch_macro_context. Without the
        # lock, each would trigger its own fetch.
        fetch_started.set()
        time.sleep(0.1)
        return _ctx("NORMAL")

    fetcher.fetch_macro_context.side_effect = slow_fetch

    stub = _StubPipeline(fetcher)

    results: list[str] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(stub._get_macro_briefing) for _ in range(8)]
        for f in futures:
            results.append(f.result())

    # All 8 callers get the same briefing
    assert len(set(results)) == 1
    assert "NORMAL" in results[0]
    # CRITICAL: Exactly ONE fetch despite 8 concurrent callers
    assert fetcher.fetch_macro_context.call_count == 1
