import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from .agents.fundamental import FundamentalAnalyst
from .agents.risk import RiskManager
from .agents.sentiment import SentimentAnalyst
from .agents.strategist import ChiefStrategist
from .agents.technical import TechnicalAnalyst
from .data.market import MarketDataFetcher
from .data.models import (
    AgentAnalysis, EarningsInfo, FinalRecommendation, FundamentalData,
    ScannerResult, Signal, StockAnalysisBundle,
)
from .data.quant_score import compute_quant_scores
from .data.regime import detect_market_regime
from .data.sentiment import SentimentDataFetcher
from .data.technical import TechnicalDataFetcher
from .llm import create_dual_llm
from .memory.episodic import EpisodicMemory
from .notify.feishu import FeishuNotifier
from .framework.workflow import WorkflowLoader, WorkflowExecutor
from .framework.context import AnalysisContext, Artifact

logger = logging.getLogger(__name__)

# ─── Symbol taxonomy ───────────────────────────────────────────────────────
# Two disjoint classes, both bypass per-company fundamentals fetching:
#
#   _PURE_INDEX_SYMBOLS  — bare indices (`^` prefixed). Not tradable by the
#                          operator; never appear in `current_positions.json`.
#                          Used only as macro / regime signals (e.g. ^VIX).
#
#   _ETF_SYMBOLS         — tradable basket products (SPY, QQQ, VPL, USO, GLD,…).
#                          Operator holds these. FundamentalAnalyst prompts
#                          carve out an ETF-aware path so LLMs do NOT emit
#                          P/E / EPS / dividend-yield commentary on them.
#
# `_INDEX_SYMBOLS` is kept as a backward-compat union so legacy callers of
# `_is_index()` (fundamentals skip, enrichment skip, event risk skip) still
# behave identically.
_PURE_INDEX_SYMBOLS: frozenset[str] = frozenset({
    "^GSPC", "^NDX", "^DJI", "^RUT", "^IXIC", "^NYA", "^VIX",
    "^FTSE", "^N225", "^HSI",
})

_ETF_SYMBOLS: frozenset[str] = frozenset({
    # Broad-market
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "ONEQ",
    # SPDR sector ETFs
    "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY",
    # Thematic / innovation / semis / biotech / REIT
    "KWEB", "ARKK", "ARKG", "ARKW", "SOXX", "SMH", "XBI", "IBB", "IYR",
    # Regional / international Vanguard
    "VPL", "VEA", "VWO", "VXUS", "VGK", "VEU", "VT", "VTV", "VUG",
    # Commodity / currency
    "USO", "UNG", "GLD", "SLV", "DBA", "DBC", "UUP",
    # Region / country
    "EWJ", "FXI", "EFA", "EEM",
})

_INDEX_SYMBOLS: frozenset[str] = _PURE_INDEX_SYMBOLS | _ETF_SYMBOLS


def _is_index(symbol: str) -> bool:
    """Return True if symbol is a market index OR a tradable ETF proxy.

    Both skip per-company fundamentals / earnings / options analysis because
    no such data applies to a basket product.
    """
    return symbol.upper() in _INDEX_SYMBOLS or symbol.startswith("^")


def is_etf(symbol: str) -> bool:
    """Return True if symbol is a tradable ETF (not a bare `^`-prefixed index).

    Distinction matters for the UX layer: ETFs get an `ETF` badge on the
    Feishu card and a persona-switched FundamentalAnalyst, while bare
    `^GSPC`-style indices are never surfaced as actionable holdings.
    """
    return symbol.upper() in _ETF_SYMBOLS


class AnalysisPipeline:

    def __init__(self, config: dict):
        self.config = config

        # Dual LLM: quick for analysts/debaters, deep for judges/strategist
        self.quick_llm, self.deep_llm = create_dual_llm(config)
        logger.info(f"LLM quick: {self.quick_llm.get_model_name()}, deep: {self.deep_llm.get_model_name()}")

        # Data fetchers
        self.market_fetcher = MarketDataFetcher()
        self.technical_fetcher = TechnicalDataFetcher()
        self.sentiment_fetcher = SentimentDataFetcher()

        # Macro fetcher (optional)
        self.macro_fetcher = None
        if config.get("macro", {}).get("enabled", True):
            try:
                from .data.macro import MacroDataFetcher
                self.macro_fetcher = MacroDataFetcher()
            except Exception as e:
                logger.warning(f"Macro data disabled: {e}")

        # Agents — analysts use quick LLM, judges/strategist use deep LLM
        self.technical_agent = TechnicalAnalyst(self.quick_llm)
        self.fundamental_agent = FundamentalAnalyst(self.quick_llm)
        self.sentiment_agent = SentimentAnalyst(self.quick_llm)
        self.risk_agent = RiskManager(self.quick_llm, language=config.get("language", "en"))
        self.strategist = ChiefStrategist(self.deep_llm, language=config.get("language", "en"))

        # Enrichment fetchers (V4)
        self.financials_fetcher = None
        self.institutional_fetcher = None
        self.analyst_fetcher = None
        self.options_fetcher = None
        enrichment = config.get("enrichment", {})
        if enrichment.get("financials", True):
            try:
                from .data.financials import FinancialStatementsFetcher
                self.financials_fetcher = FinancialStatementsFetcher()
            except Exception as e:
                logger.warning(f"Financial statements fetcher disabled: {e}")
        if enrichment.get("institutional", True):
            try:
                from .data.institutional import InstitutionalDataFetcher
                self.institutional_fetcher = InstitutionalDataFetcher()
            except Exception as e:
                logger.warning(f"Institutional data fetcher disabled: {e}")
        if enrichment.get("analyst_intelligence", True):
            try:
                from .data.analyst import AnalystIntelligenceFetcher
                self.analyst_fetcher = AnalystIntelligenceFetcher()
            except Exception as e:
                logger.warning(f"Analyst intelligence fetcher disabled: {e}")
        if enrichment.get("options", True):
            try:
                from .data.options import OptionsDataFetcher
                self.options_fetcher = OptionsDataFetcher()
            except Exception as e:
                logger.warning(f"Options data fetcher disabled: {e}")

        # V6 fetchers: cross-asset, event risk
        self.cross_asset_fetcher = None
        self.event_risk_fetcher = None
        if config.get("cross_asset", {}).get("enabled", True):
            try:
                from .data.cross_asset import CrossAssetFetcher
                ca_cfg = config.get("cross_asset", {})
                self.cross_asset_fetcher = CrossAssetFetcher(
                    cache_hours=ca_cfg.get("cache_hours", 4),
                )
            except Exception as e:
                logger.warning(f"Cross-asset fetcher disabled: {e}")
        if config.get("event_risk", {}).get("enabled", True):
            try:
                from .data.events import EventRiskFetcher
                evt_cfg = config.get("event_risk", {})
                self.event_risk_fetcher = EventRiskFetcher(
                    macro_alert_days=evt_cfg.get("macro_alert_days", 5),
                    earnings_gap_quarters=evt_cfg.get("earnings_gap_quarters", 8),
                )
            except Exception as e:
                logger.warning(f"Event risk fetcher disabled: {e}")

        # ML predictor (Tier 4) + drift monitor
        self.ml_predictor = None
        self.drift_monitor = None
        ml_cfg = config.get("ml", {})
        if ml_cfg.get("enabled", True):
            try:
                from .ml.predictor import LGBMPredictor
                model_path = ml_cfg.get("model_path", None)
                self.ml_predictor = LGBMPredictor(model_path=model_path)
                if self.ml_predictor.model_available:
                    logger.info(f"ML predictor loaded (version={self.ml_predictor.model_version})")
                    # Initialize drift monitor and check model staleness
                    try:
                        from .ml.drift_monitor import DriftMonitor
                        self.drift_monitor = DriftMonitor()
                        staleness = self.drift_monitor.check_model_staleness(
                            self.ml_predictor.model_path,
                        )
                        if staleness["stale"]:
                            logger.warning(f"[DriftMonitor] {staleness['message']}")
                    except Exception as dm_err:
                        logger.debug(f"Drift monitor init failed: {dm_err}")
                else:
                    logger.info("ML predictor in no-op mode (no trained model found — run scripts/train_ml_model.py)")
            except Exception as e:
                logger.warning(f"ML predictor disabled: {e}")

        # Notifier
        self.notifier = FeishuNotifier(config=config)

        # Episodic memory
        memory_dir = config.get("memory", {}).get("dir", "data/memory")
        self.memory = EpisodicMemory(memory_dir=memory_dir, llm=self.quick_llm)

        # Scoring thresholds from config (externalized, calibratable)
        from .data.quant_score import ScoringThresholds
        self._scoring_thresholds = ScoringThresholds(config.get("scoring"))

        # Cached macro data, market regime, and macro-RAG briefing (fetched once per run)
        self._cached_macro = None
        self._cached_regime = None
        self._cached_macro_context = None
        self._cached_macro_briefing: Optional[str] = None
        # Serialises concurrent _get_macro_briefing calls from ThreadPoolExecutor
        # workers so only ONE FRED + yfinance round-trip happens per pipeline
        # lifetime (the rest hit the cache). Without this, N workers racing on
        # the None-check each trigger an independent fetch.
        self._macro_briefing_lock = threading.Lock()

        # Enrichment failure counters — alert when failure rate is high
        self._enrichment_attempts: dict[str, int] = {
            "financials": 0, "institutional": 0, "analyst": 0, "options": 0
        }
        self._enrichment_failures: dict[str, int] = {
            "financials": 0, "institutional": 0, "analyst": 0, "options": 0
        }
        self._enrichment_alert_threshold = 0.5  # alert if >50% failures

    def _check_enrichment_health(self, fetcher_name: str) -> None:
        """Log an error and optionally send a Feishu alert when enrichment failure rate is high.

        Called after each enrichment failure. Alerts once per session when the failure
        rate exceeds the threshold — prevents log spam while ensuring visibility.
        """
        attempts = self._enrichment_attempts.get(fetcher_name, 0)
        failures = self._enrichment_failures.get(fetcher_name, 0)
        if attempts < 2:
            return  # not enough data yet
        rate = failures / attempts
        if rate >= self._enrichment_alert_threshold:
            msg = (
                f"Enrichment fetcher '{fetcher_name}' has a high failure rate: "
                f"{failures}/{attempts} ({rate:.0%}). Scores will default to neutral (50). "
                f"Check API availability or yfinance version."
            )
            logger.error(msg)
            # Send Feishu alert if configured — uses existing notifier
            alerts_cfg = self.config.get("alerts", {})
            if alerts_cfg.get("feishu_enabled", False):
                try:
                    self.notifier.send_text(f"[ALERT] {msg}")
                except Exception:
                    pass  # alert sending should never crash the pipeline
            # Reset counters so alert fires again after another full cycle
            self._enrichment_attempts[fetcher_name] = 0
            self._enrichment_failures[fetcher_name] = 0

    def _get_macro(self):
        if self._cached_macro is None and self.macro_fetcher:
            self._cached_macro = self.macro_fetcher.fetch_macro_data()
        return self._cached_macro

    def _get_regime(self):
        if self._cached_regime is None:
            try:
                self._cached_regime = detect_market_regime(self._get_macro())
                logger.info(f"Market regime: {self._cached_regime.regime} (score={self._cached_regime.regime_score})")
            except Exception as e:
                logger.warning(f"Market regime detection failed: {e}")
        return self._cached_regime

    def _get_macro_briefing(self) -> str:
        """Fetch the Macro-RAG briefing once per pipeline lifetime.

        Returns the Markdown string (possibly empty). Routed only into
        ChiefStrategist and RiskManager prompts — Tech/Fund/Sentiment agents
        never see it, to keep their token footprint tight.

        Thread-safety: uses double-checked locking. The fast path (cache hit)
        is lock-free — only the first caller under contention takes the lock
        and pays the fetch cost; subsequent waiters see the populated cache
        when they acquire the lock and return immediately.

        Failure modes: any exception in the fetcher or builder → empty string.
        Never raises.
        """
        # Fast path: cache hit, lock-free.
        if self._cached_macro_briefing is not None:
            return self._cached_macro_briefing

        # Slow path: serialise the fetch so concurrent workers (e.g. from
        # ThreadPoolExecutor inside enrich_batch) don't each trigger a
        # separate FRED/yfinance round-trip.
        with self._macro_briefing_lock:
            # Re-check after acquiring the lock — another thread may have
            # populated the cache while we were waiting.
            if self._cached_macro_briefing is not None:
                return self._cached_macro_briefing

            if not self.macro_fetcher:
                self._cached_macro_briefing = ""
                return self._cached_macro_briefing

            try:
                from .rag.context_builder import build_macro_briefing
                self._cached_macro_context = self.macro_fetcher.fetch_macro_context()
                self._cached_macro_briefing = build_macro_briefing(self._cached_macro_context)
                if self._cached_macro_briefing:
                    logger.info(
                        "Macro briefing ready: stress=%s, quality=%s, %d chars",
                        self._cached_macro_context.stress_level,
                        self._cached_macro_context.data_quality,
                        len(self._cached_macro_briefing),
                    )
            except Exception as e:
                logger.warning("Macro briefing build failed — agents will run without it: %s", e)
                self._cached_macro_briefing = ""
            return self._cached_macro_briefing

    def _check_quant_llm_alignment(self, bundle, results: dict) -> str:
        """Detect and report disagreements between quant scores and LLM agents.

        Returns additional context string to feed to the strategist.
        """
        quant = getattr(bundle, '_quant_scores', None)
        if not quant:
            return ""

        disagreements = []
        quant_signal = "HOLD"
        if quant.overall_score >= 75:
            quant_signal = "STRONG_BUY"
        elif quant.overall_score >= 65:
            quant_signal = "BUY"
        elif quant.overall_score <= 25:
            quant_signal = "STRONG_SELL"
        elif quant.overall_score <= 35:
            quant_signal = "SELL"

        bullish_signals = {"BUY", "STRONG_BUY"}
        bearish_signals = {"SELL", "STRONG_SELL"}

        for agent_name, analysis in results.items():
            agent_signal = analysis.signal.value

            # Major disagreement: quant says buy, agent says sell (or vice versa)
            if quant_signal in bullish_signals and agent_signal in bearish_signals:
                disagreements.append(
                    f"MAJOR DISAGREEMENT: Quant score {quant.overall_score:.0f} suggests {quant_signal}, "
                    f"but {agent_name} says {agent_signal} ({analysis.confidence:.0%}). "
                    f"Reason: {analysis.reasoning[:100]}"
                )
            elif quant_signal in bearish_signals and agent_signal in bullish_signals:
                disagreements.append(
                    f"MAJOR DISAGREEMENT: Quant score {quant.overall_score:.0f} suggests {quant_signal}, "
                    f"but {agent_name} says {agent_signal} ({analysis.confidence:.0%}). "
                    f"Reason: {analysis.reasoning[:100]}"
                )

        if disagreements:
            logger.warning(f"  Quant-LLM disagreements for {bundle.symbol}:")
            for d in disagreements:
                logger.warning(f"    {d}")

            return (
                "\n\n--- QUANT-LLM DISAGREEMENT ALERT ---\n"
                "The following major disagreements between quantitative scores and LLM agents were detected. "
                "You MUST explicitly address each disagreement and explain which side you agree with and why:\n"
                + "\n".join(f"• {d}" for d in disagreements)
            )

        return ""

    def _register_handlers(self) -> dict:
        """Register workflow step handlers bridging to existing agents."""
        handlers = {}

        # Data fetcher
        handlers[("data_fetcher", "fetch_all")] = lambda ctx, inputs: self.fetch_data(
            ctx.symbol, ctx.company_name
        )

        # Regime detector
        handlers[("regime_detector", "detect")] = lambda ctx, inputs: self._get_regime()

        # Quant score
        def _quant_handler(ctx, inputs):
            bundle = ctx.get_data("fetch_data")
            if bundle:
                from .data.quant_score import compute_quant_scores
                regime = ctx.get_data("market_regime")
                regime_label = regime.regime if regime else None
                return compute_quant_scores(
                    bundle.price, bundle.technicals, bundle.fundamentals,
                    thresholds=self._scoring_thresholds,
                    market_regime=regime_label,
                )
            return None
        handlers[("quant_calculator", "compute")] = _quant_handler

        # Memory recall
        def _memory_handler(ctx, inputs):
            bundle = ctx.get_data("fetch_data")
            if bundle:
                past = self.memory.recall(
                    ctx.symbol,
                    f"{bundle.fundamentals.sector or ''} price:{bundle.price.current_price} "
                    f"change:{bundle.price.change_pct}",
                )
                return self.memory.format_recall_context(past)
            return ""
        handlers[("episodic_memory", "recall")] = _memory_handler

        # Analyst agents
        def _make_agent_handler(agent):
            def handler(ctx, inputs):
                bundle = ctx.get_data("fetch_data")
                quant = ctx.get_data("quant_score")
                regime = ctx.get_data("market_regime")
                if bundle:
                    if quant:
                        bundle._quant_scores = quant
                    if regime:
                        bundle._market_regime = regime
                    return agent.analyze(bundle)
                return None
            return handler

        handlers[("technical_analyst", "analyze_stock")] = _make_agent_handler(self.technical_agent)
        handlers[("fundamental_analyst", "analyze_stock")] = _make_agent_handler(self.fundamental_agent)
        handlers[("sentiment_analyst", "analyze_stock")] = _make_agent_handler(self.sentiment_agent)

        # Debate
        def _debate_handler(ctx, inputs):
            from .agents.bull_bear import DebateManager
            rounds = self.config.get("debate", {}).get("rounds", 3)
            mgr = DebateManager(self.quick_llm, rounds=rounds)
            bundle = ctx.get_data("fetch_data")
            return mgr.run_debate(
                bundle, ctx.get_data("technical_analysis"),
                ctx.get_data("fundamental_analysis"), ctx.get_data("sentiment_analysis"),
            )
        handlers[("debate_manager", "debate")] = _debate_handler

        # Philosophy
        def _philosophy_handler(ctx, inputs):
            from .agents.philosophy import PhilosophyDebateManager
            mgr = PhilosophyDebateManager(self.quick_llm, language=self.config.get("language", "en"))
            bundle = ctx.get_data("fetch_data")
            return mgr.run_debate(bundle)
        handlers[("philosophy_manager", "debate")] = _philosophy_handler

        # Sector
        def _sector_handler(ctx, inputs):
            from .agents.sector import SectorAnalyst
            analyst = SectorAnalyst(self.quick_llm, language=self.config.get("language", "en"))
            bundle = ctx.get_data("fetch_data")
            return analyst.compare(bundle)
        handlers[("sector_analyst", "compare")] = _sector_handler

        # Risk assessment
        def _risk_handler(ctx, inputs):
            risk_debate_cfg = self.config.get("risk_debate", {})
            bundle = ctx.get_data("fetch_data")
            if risk_debate_cfg.get("enabled", False):
                from .agents.risk_debate import RiskDebateManager
                from .data.models import RiskAssessment
                mgr = RiskDebateManager(self.quick_llm, judge_llm=self.deep_llm, rounds=risk_debate_cfg.get("rounds", 1))
                result = mgr.run_debate(
                    bundle, ctx.get_data("technical_analysis"),
                    ctx.get_data("fundamental_analysis"), ctx.get_data("sentiment_analysis"),
                )
                return RiskAssessment(
                    risk_level=result.final_risk_level, max_position_pct=result.max_position_pct,
                    stop_loss_pct=result.stop_loss_pct, risk_reward_ratio=result.risk_reward_ratio,
                    key_risks=result.key_risks, reasoning=result.reasoning,
                )
            return self.risk_agent.analyze(bundle)
        handlers[("risk_manager", "assess")] = _risk_handler

        # Strategist synthesis
        def _synthesize_handler(ctx, inputs):
            bundle = ctx.get_data("fetch_data")
            return self.strategist.synthesize(
                bundle, ctx.get_data("technical_analysis"),
                ctx.get_data("fundamental_analysis"), ctx.get_data("sentiment_analysis"),
                ctx.get_data("risk_assessment"),
                debate=ctx.get_data("bull_bear_debate"),
                sector=ctx.get_data("sector_comparison"),
                memory_context=ctx.get_data("memory_recall") or "",
                philosophy=ctx.get_data("philosophy_debate"),
            )
        handlers[("chief_strategist", "synthesize")] = _synthesize_handler

        return handlers

    def analyze_stock_workflow(
        self,
        symbol: str,
        company_name: str,
        on_progress=None,
    ) -> FinalRecommendation:
        """Workflow-based stock analysis using DAG executor."""
        from pathlib import Path

        # Load workflow
        project_root = Path(__file__).resolve().parent.parent
        workflow = WorkflowLoader.load(project_root / "workflows" / "stock_analysis.yaml")

        # Create context
        context = AnalysisContext(symbol=symbol, company_name=company_name, config=self.config)

        # Register handlers
        handlers = self._register_handlers()

        # Progress adapter
        def progress_adapter(step_id, msg):
            if on_progress:
                on_progress(msg)

        max_workers = self.config.get("pipeline", {}).get("max_workers", 5)
        executor = WorkflowExecutor(
            workflow=workflow,
            handlers=handlers,
            config=self.config,
            max_workers=max_workers,
            on_progress=progress_adapter,
        )

        logger.info(f"Running workflow '{workflow.name}' for {symbol}...")
        context = executor.execute(context)

        # Extract final recommendation
        recommendation = context.get_data("synthesize")
        if recommendation is None:
            raise RuntimeError(f"Workflow failed to produce recommendation for {symbol}")

        # Enrich result (same as analyze_stock)
        bundle = context.get_data("fetch_data")
        chart_path = getattr(bundle, "_chart_path", None) if bundle else None
        recommendation.chart_path = chart_path

        quant_scores = context.get_data("quant_score")
        if quant_scores:
            recommendation.quant_score = quant_scores.overall_score
            recommendation.quant_summary = quant_scores.summary()

        regime = context.get_data("market_regime")
        if regime:
            recommendation.market_regime = regime.summary()

        philosophy_result = context.get_data("philosophy_debate")
        if philosophy_result:
            recommendation.philosophy_summary = philosophy_result.synthesis

        logger.info(f"  FINAL (workflow): {recommendation.signal.value} ({recommendation.confidence:.0%})")
        return recommendation

    def _portfolio_nav(self) -> float:
        """Resolve portfolio NAV from config. Falls back to stress_test.portfolio_nav for
        backward compatibility. Used by agents for position-sized dollar-risk math."""
        strat_nav = self.config.get("strategy", {}).get("portfolio_nav")
        if strat_nav is not None:
            return float(strat_nav)
        return float(self.config.get("stress_test", {}).get("portfolio_nav", 100_000))

    def fetch_data(self, symbol: str, company_name: str, defer_ml: bool = False) -> StockAnalysisBundle:
        analysis_cfg = self.config.get("analysis", {})
        period = analysis_cfg.get("history_period", "3mo")
        tech_cfg = analysis_cfg.get("technical", {})
        news_days = analysis_cfg.get("news_days", 7)

        logger.info(f"Fetching data for {symbol}...")

        price_data = self.market_fetcher.fetch_price_data(symbol, period)
        is_idx = _is_index(symbol)

        # Auto-resolve company name if empty
        if not company_name:
            try:
                import yfinance as yf
                company_name = yf.Ticker(symbol).info.get("shortName", symbol)
            except Exception:
                company_name = symbol

        if is_idx:
            # Indices have no P/E, earnings, balance sheet — use a minimal stub
            fundamentals = FundamentalData(symbol=symbol, sector="Market Index", industry="Index / ETF")
            logger.info(f"  {symbol} detected as market index — skipping fundamental fetch")
        else:
            fundamentals = self.market_fetcher.fetch_fundamentals(symbol)
        history_df = self.market_fetcher.get_history_dataframe(symbol, period)
        technicals = self.technical_fetcher.compute_indicators(
            symbol, history_df,
            rsi_length=tech_cfg.get("rsi_length", 14),
            macd_fast=tech_cfg.get("macd_fast", 12),
            macd_slow=tech_cfg.get("macd_slow", 26),
            macd_signal=tech_cfg.get("macd_signal", 9),
            bb_length=tech_cfg.get("bb_length", 20),
            bb_std=tech_cfg.get("bb_std", 2.0),
            sma_short=tech_cfg.get("sma_short", 20),
            sma_long=tech_cfg.get("sma_long", 50),
            ema_short=tech_cfg.get("ema_short", 12),
            ema_long=tech_cfg.get("ema_long", 26),
        )
        sentiment = self.sentiment_fetcher.fetch_sentiment(symbol, news_days)

        # Earnings info (not applicable to indices)
        earnings = EarningsInfo(symbol=symbol) if is_idx else self.market_fetcher.fetch_earnings_info(symbol)

        # Weekly technicals (multi-timeframe)
        weekly_technicals = None
        try:
            weekly_df = self.market_fetcher.get_history_dataframe(symbol, "1y")
            # Resample to weekly
            weekly_df = weekly_df.resample("W").agg({
                "Open": "first", "High": "max", "Low": "min",
                "Close": "last", "Volume": "sum",
            }).dropna()
            if len(weekly_df) >= 20:
                weekly_technicals = self.technical_fetcher.compute_indicators(
                    symbol, weekly_df, **{k: v for k, v in tech_cfg.items()},
                )
        except Exception:
            pass

        # Chart generation
        chart_path = None
        if self.config.get("charts", {}).get("enabled", False):
            try:
                from .data.charts import generate_chart
                chart_cfg = self.config.get("charts", {})
                chart_path = generate_chart(
                    symbol=symbol, history_df=history_df,
                    indicators=chart_cfg.get("indicators", ["sma20", "sma50", "volume", "rsi"]),
                    style=chart_cfg.get("style", "yahoo"),
                )
            except Exception as e:
                logger.warning(f"Chart generation failed for {symbol}: {e}")

        bundle = StockAnalysisBundle(
            symbol=symbol, company_name=company_name,
            price=price_data, fundamentals=fundamentals,
            technicals=technicals, sentiment=sentiment,
            macro=self._get_macro(), earnings=earnings,
            weekly_technicals=weekly_technicals,
        )
        bundle._history_df = history_df  # type: ignore  # store for exit manager
        bundle._is_index = is_idx  # type: ignore
        bundle._is_etf = is_etf(symbol)  # type: ignore  # Feishu badge + FundAnalyst persona hint

        # V4: Enrichment data fetching — skipped for market indices (no applicable data)
        if is_idx:
            logger.info(f"  {symbol} is an index — skipping institutional/analyst/options enrichment")
        if self.financials_fetcher and not is_idx:
            self._enrichment_attempts["financials"] += 1
            try:
                bundle.financial_statements = self.financials_fetcher.fetch(symbol)
                logger.info(f"  Financial statements fetched for {symbol}")
            except Exception as e:
                self._enrichment_failures["financials"] += 1
                logger.warning(f"Financial statements fetch failed for {symbol}: {e}")
                self._check_enrichment_health("financials")

        if self.institutional_fetcher and not is_idx:
            self._enrichment_attempts["institutional"] += 1
            try:
                bundle.institutional = self.institutional_fetcher.fetch(symbol)
                logger.info(f"  Institutional data fetched for {symbol}")
            except Exception as e:
                self._enrichment_failures["institutional"] += 1
                logger.warning(f"Institutional data fetch failed for {symbol}: {e}")
                self._check_enrichment_health("institutional")

        if self.analyst_fetcher and not is_idx:
            self._enrichment_attempts["analyst"] += 1
            try:
                bundle.analyst_intel = self.analyst_fetcher.fetch(symbol)
                logger.info(f"  Analyst intelligence fetched for {symbol}")
            except Exception as e:
                self._enrichment_failures["analyst"] += 1
                logger.warning(f"Analyst intelligence fetch failed for {symbol}: {e}")
                self._check_enrichment_health("analyst")

        if self.options_fetcher and not is_idx:
            self._enrichment_attempts["options"] += 1
            try:
                bundle.options = self.options_fetcher.fetch(symbol)
                logger.info(f"  Options data fetched for {symbol}")
            except Exception as e:
                self._enrichment_failures["options"] += 1
                logger.warning(f"Options data fetch failed for {symbol}: {e}")
                self._check_enrichment_health("options")

        # ML prediction score (Tier 4)
        if self.ml_predictor:
            try:
                # Use extended history for better feature quality
                long_df = self.market_fetcher.get_history_dataframe(symbol, "2y")
                bundle._ml_history_df = long_df  # type: ignore  # store for batch ranking
                if not defer_ml:
                    ml_score = self.ml_predictor.predict(symbol, long_df)
                    bundle.ml_score = ml_score
                    if ml_score.model_available:
                        logger.info(
                            f"  ML score for {symbol}: {ml_score.ml_score:.1f} "
                            f"({ml_score.predicted_direction}, p_up={ml_score.probability_up:.3f})"
                        )
                        # Log prediction for drift monitoring
                        if self.drift_monitor:
                            try:
                                self.drift_monitor.log_prediction(
                                    symbol, ml_score.ml_score,
                                    ml_score.predicted_direction, ml_score.probability_up,
                                )
                            except Exception:
                                pass  # never let monitoring crash the pipeline
            except Exception as e:
                logger.warning(f"ML prediction failed for {symbol}: {e}")

        # Compute quantitative scores (with enrichment data + regime awareness)
        signal_dyn = None
        try:
            regime_label = self._cached_regime.regime if self._cached_regime else None
            quant_scores = compute_quant_scores(
                price_data, technicals, fundamentals,
                options=bundle.options,
                institutional=bundle.institutional,
                analyst_intel=bundle.analyst_intel,
                thresholds=self._scoring_thresholds,
                market_regime=regime_label,
            )

            # V6: Signal dynamics (requires history_df + quant score)
            try:
                from .data.signal_dynamics import compute_signal_dynamics
                signal_dyn = compute_signal_dynamics(
                    symbol, history_df, quant_scores.overall_score, technicals,
                )
                if signal_dyn:
                    bundle.signal_dynamics = signal_dyn
                    # Re-compute with dynamics modifier
                    quant_scores = compute_quant_scores(
                        price_data, technicals, fundamentals,
                        options=bundle.options,
                        institutional=bundle.institutional,
                        analyst_intel=bundle.analyst_intel,
                        thresholds=self._scoring_thresholds,
                        signal_dynamics=signal_dyn,
                        market_regime=regime_label,
                    )
                    logger.debug(f"  Signal dynamics for {symbol}: "
                                f"regime={signal_dyn.regime_of_signal}, "
                                f"delta={signal_dyn.score_delta_5d:+.1f}, "
                                f"dynamics_score={signal_dyn.dynamics_score:.0f}")
            except Exception as e:
                logger.debug(f"Signal dynamics failed for {symbol}: {e}")

            bundle._quant_scores = quant_scores  # type: ignore
            logger.info(f"  Quant scores for {symbol}: Overall={quant_scores.overall_score:.0f} "
                       f"(Tech={quant_scores.technical_composite:.0f}, Fund={quant_scores.fundamental_composite:.0f}"
                       f"{f', Enrich={quant_scores.enrichment_composite:.0f}' if quant_scores._has_enrichment() else ''})")
        except Exception as e:
            logger.warning(f"Quant scoring failed for {symbol}: {e}")
            bundle._quant_scores = None  # type: ignore

        # V6: Cross-asset context (skipped for indices — "Market Index" has no peer sector ETF)
        if self.cross_asset_fetcher and fundamentals.sector and not is_idx:
            try:
                bundle.cross_asset = self.cross_asset_fetcher.fetch(fundamentals.sector)
                if bundle.cross_asset:
                    logger.debug(f"  Cross-asset for {symbol}: score={bundle.cross_asset.cross_asset_score:.0f} "
                                f"(sector RS={bundle.cross_asset.sector_rs_score:.0f})")
            except Exception as e:
                logger.debug(f"Cross-asset fetch failed for {symbol}: {e}")

        # V6: Event risk (skipped for indices — earnings_history / earnings_dates
        # 404 for every ETF and there are no single-company gap events to score).
        if self.event_risk_fetcher and not is_idx:
            try:
                bundle.event_risk_detail = self.event_risk_fetcher.fetch(
                    symbol, options=bundle.options, earnings=bundle.earnings,
                )
                if bundle.event_risk_detail:
                    logger.debug(f"  Event risk for {symbol}: score={bundle.event_risk_detail.event_risk_score:.0f} "
                                f"(FOMC={bundle.event_risk_detail.fomc_within_5d}, "
                                f"CPI={bundle.event_risk_detail.cpi_within_5d})")
            except Exception as e:
                logger.debug(f"Event risk fetch failed for {symbol}: {e}")

        # Attach market regime
        bundle._market_regime = self._get_regime()  # type: ignore

        # Store chart path for later use
        bundle._chart_path = chart_path  # type: ignore
        return bundle

    def _apply_batch_ml_scores(self, bundles: list[StockAnalysisBundle]) -> None:
        """Apply cross-sectional rank-normalized ML scores to all bundles."""
        if not self.ml_predictor:
            return

        history_dict: dict[str, "pd.DataFrame"] = {}
        for b in bundles:
            df = getattr(b, "_ml_history_df", None)
            if df is not None and len(df) > 0:
                history_dict[b.symbol] = df

        if len(history_dict) < 3:
            # Too few stocks for meaningful ranking; fall back to per-stock scoring
            for b in bundles:
                if b.ml_score is None and b.symbol in history_dict:
                    try:
                        b.ml_score = self.ml_predictor.predict(b.symbol, history_dict[b.symbol])
                    except Exception as e:
                        logger.warning(f"ML prediction failed for {b.symbol}: {e}")
            return

        try:
            ranked_scores = self.ml_predictor.predict_batch(history_dict, cross_sectional_rank=True)
            for b in bundles:
                if b.symbol in ranked_scores:
                    b.ml_score = ranked_scores[b.symbol]
                    if b.ml_score.model_available:
                        logger.info(
                            f"  ML score (ranked) for {b.symbol}: {b.ml_score.ml_score:.1f} "
                            f"({b.ml_score.predicted_direction})"
                        )
        except Exception as e:
            logger.warning(f"Batch ML scoring failed: {e}")

    def _analyze_from_bundle(
        self,
        bundle: StockAnalysisBundle,
        on_progress=None,
    ) -> FinalRecommendation:
        """Run agent analysis on a pre-fetched bundle (with ML scores already assigned)."""
        symbol = bundle.symbol
        chart_path = getattr(bundle, "_chart_path", None)
        logger.info(f"Running agents for {symbol} (price: ${bundle.price.current_price})...")
        if on_progress:
            on_progress(
                f"📥 **{symbol}** 数据获取完成 · 当前价 ${bundle.price.current_price:.2f} "
                f"({bundle.price.change_pct:+.1f}%)\n🤖 正在运行技术面 · 基本面 · 情绪三大分析师..."
            )

        # Recall past trade memories for this situation
        memory_context = ""
        if self.config.get("memory", {}).get("enabled", True):
            past_memories = self.memory.recall(
                symbol,
                f"{bundle.fundamentals.sector or ''} price:{bundle.price.current_price} "
                f"change:{bundle.price.change_pct}",
            )
            memory_context = self.memory.format_recall_context(past_memories)

        is_idx = getattr(bundle, "_is_index", _is_index(bundle.symbol))

        # Run specialist agents in parallel.
        # For market indices: skip fundamental agent (no P/E, earnings, or balance sheet applies).
        results: dict = {}
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures: dict = {
                executor.submit(self.technical_agent.analyze, bundle): "technical",
                executor.submit(self.sentiment_agent.analyze, bundle): "sentiment",
            }
            if not is_idx:
                futures[executor.submit(self.fundamental_agent.analyze, bundle)] = "fundamental"

            for future in as_completed(futures):
                agent_name = futures[future]
                try:
                    results[agent_name] = future.result()
                    logger.info(f"  {agent_name}: {results[agent_name].signal.value} ({results[agent_name].confidence:.0%})")
                except Exception as e:
                    logger.error(f"  {agent_name} failed: {e}")
                    raise

        if is_idx:
            # Provide a stub fundamental result so the strategist always has all three inputs
            results["fundamental"] = AgentAnalysis(
                agent_name="fundamental_analyst",
                signal=Signal.HOLD,
                confidence=0.5,
                reasoning=(
                    f"{bundle.symbol} is a market index — traditional fundamental analysis "
                    "(P/E ratio, EPS, balance sheet, institutional holders) does not apply. "
                    "Index direction is driven by macro regime, breadth, monetary policy, and "
                    "aggregate earnings revisions across constituent companies. "
                    "See macro data and technical structure for directional signals."
                ),
                key_factors=[
                    "Market index — no single-company fundamentals applicable",
                    "Direction driven by macro regime and aggregate earnings revisions",
                    "Technical structure and breadth indicators are primary signals",
                ],
            )
            logger.info("  fundamental: skipped (market index) — context stub provided")

        if on_progress:
            signals = " · ".join(
                f"{k}:{v.signal.value}" for k, v in results.items()
            )
            on_progress(f"✅ 分析师完成 ({signals})\n🧠 正在综合研判，生成最终建议...")

        # Optional: Bull/Bear Debate (investment thesis)
        debate_result = None
        if self.config.get("debate", {}).get("enabled", False):
            from .agents.bull_bear import DebateManager
            rounds = self.config.get("debate", {}).get("rounds", 3)
            debate_mgr = DebateManager(self.quick_llm, rounds=rounds)
            logger.info(f"  Running bull/bear debate ({rounds} rounds)...")
            debate_result = debate_mgr.run_debate(
                bundle, results["technical"], results["fundamental"], results["sentiment"],
            )

        # Optional: Sector Comparison (skipped for market indices — they ARE the benchmark)
        sector_result = None
        if self.config.get("sector", {}).get("enabled", True) and not is_idx:
            try:
                from .agents.sector import SectorAnalyst
                sector_analyst = SectorAnalyst(self.quick_llm, language=self.config.get("language", "en"))
                sector_result = sector_analyst.compare(bundle)
                logger.info(f"  sector: {sector_result.relative_valuation}, {sector_result.relative_momentum}")
            except Exception as e:
                logger.warning(f"  sector comparison failed: {e}")

        # Optional: Philosophy Agents (replaces or supplements bull/bear debate)
        philosophy_result = None
        philosophy_cfg = self.config.get("philosophy", {})
        if philosophy_cfg.get("enabled", False):
            from .agents.philosophy import PhilosophyDebateManager
            logger.info("  Running philosophy agents (Buffett, Damodaran, Wood, Burry, Lynch)...")
            philosophy_mgr = PhilosophyDebateManager(
                self.quick_llm, language=self.config.get("language", "en"),
            )
            philosophy_result = philosophy_mgr.run_debate(bundle)
            logger.info(f"  philosophy consensus: {philosophy_result.consensus_signal or 'no consensus'}")
            if philosophy_result.key_disagreements:
                for d in philosophy_result.key_disagreements[:2]:
                    logger.info(f"    disagreement: {d[:80]}")

        # Risk assessment: 3-way debate or single agent
        risk_debate_cfg = self.config.get("risk_debate", {})
        if risk_debate_cfg.get("enabled", False):
            from .agents.risk_debate import RiskDebateManager
            risk_rounds = risk_debate_cfg.get("rounds", 1)
            risk_debate_mgr = RiskDebateManager(
                self.quick_llm, judge_llm=self.deep_llm, rounds=risk_rounds,
            )
            logger.info(f"  Running risk debate ({risk_rounds} round(s), 3 analysts)...")
            risk_debate_result = risk_debate_mgr.run_debate(
                bundle, results["technical"], results["fundamental"], results["sentiment"],
            )
            # Convert RiskDebateResult → RiskAssessment for strategist compatibility
            from .data.models import RiskAssessment
            risk_result = RiskAssessment(
                risk_level=risk_debate_result.final_risk_level,
                max_position_pct=risk_debate_result.max_position_pct,
                stop_loss_pct=risk_debate_result.stop_loss_pct,
                risk_reward_ratio=risk_debate_result.risk_reward_ratio,
                key_risks=risk_debate_result.key_risks,
                reasoning=risk_debate_result.reasoning,
            )
        else:
            risk_result = self.risk_agent.analyze(bundle)

        logger.info(f"  risk: {risk_result.risk_level} (max position {risk_result.max_position_pct}%)")

        # Quant-LLM disagreement detection
        quant_llm_alert = self._check_quant_llm_alignment(bundle, results)
        if quant_llm_alert:
            memory_context += quant_llm_alert

        # Synthesize (deep LLM for strategist)
        recommendation = self.strategist.synthesize(
            bundle, results["technical"], results["fundamental"],
            results["sentiment"], risk_result,
            debate=debate_result, sector=sector_result,
            memory_context=memory_context,
            philosophy=philosophy_result,
        )
        recommendation.chart_path = chart_path

        # Attach quant scores and regime to recommendation
        quant_scores = getattr(bundle, '_quant_scores', None)
        if quant_scores:
            decay_half_life = self.config.get("strategy", {}).get("signal_decay_half_life_days", 7)
            decayed = quant_scores.decayed_overall_score(half_life_days=decay_half_life)
            recommendation.quant_score = decayed
            recommendation.quant_summary = quant_scores.summary()
            if abs(decayed - quant_scores.overall_score) > 1.0:
                logger.info(
                    f"  Signal decay applied: raw={quant_scores.overall_score:.1f} → "
                    f"decayed={decayed:.1f} (age={( __import__('datetime').datetime.utcnow() - quant_scores.computed_at).total_seconds()/86400:.1f}d)"
                )

        regime = getattr(bundle, '_market_regime', None)
        if regime:
            recommendation.market_regime = regime.summary()

        # Attach philosophy summary
        if philosophy_result:
            recommendation.philosophy_summary = philosophy_result.synthesis

        # V6: Apply ML prediction uncertainty penalty to confidence
        if bundle.ml_score and bundle.ml_score.model_available:
            uncertainty = bundle.ml_score.prediction_uncertainty
            if uncertainty > 0.15:
                # High horizon disagreement → reduce confidence by up to 10%
                penalty = min((uncertainty - 0.15) * 0.5, 0.10)
                conf_floor = self.config.get("strategy", {}).get("confidence", {}).get("floor", 0.30)
                original_conf = recommendation.confidence
                recommendation.confidence = max(recommendation.confidence - penalty, conf_floor)
                if penalty > 0.01:
                    logger.info(
                        f"  ML uncertainty penalty: {original_conf:.0%} → {recommendation.confidence:.0%} "
                        f"(uncertainty={uncertainty:.3f})"
                    )

        # V6: Attach signal dynamics, cross-asset, event risk, and stress test summaries
        if bundle.signal_dynamics:
            sd = bundle.signal_dynamics
            recommendation.signal_dynamics_summary = (
                f"Signal regime: {sd.regime_of_signal} | "
                f"5d delta: {sd.score_delta_5d:+.1f} | "
                f"Acceleration: {sd.score_acceleration:+.1f} | "
                f"Consensus: {sd.consensus_count} dimensions aligned | "
                f"RSI delta: {sd.rsi_delta_5d:+.1f} | "
                f"Dynamics score: {sd.dynamics_score:.0f}/100"
            )
        if bundle.cross_asset:
            ca = bundle.cross_asset
            recommendation.cross_asset_summary = (
                f"Sector ({ca.sector_etf}) RS: {ca.sector_rs_score:.0f}/100 | "
                f"DXY 20d: {ca.dxy_roc_20:+.2%} | " if ca.dxy_roc_20 else f"Sector ({ca.sector_etf}) RS: {ca.sector_rs_score:.0f}/100 | "
            ) + (
                f"Credit spread: {'tightening' if ca.credit_spread_proxy and ca.credit_spread_proxy > 0 else 'widening'} | " if ca.credit_spread_proxy else ""
            ) + f"Cross-asset score: {ca.cross_asset_score:.0f}/100"
        if bundle.event_risk_detail:
            er = bundle.event_risk_detail
            parts = [f"Event risk score: {er.event_risk_score:.0f}/100"]
            if er.days_until_earnings is not None:
                parts.append(f"Earnings in {er.days_until_earnings}d (avg gap: {er.avg_earnings_gap_pct:.1f}%)")
            if er.fomc_within_5d:
                parts.append("FOMC within 5d")
            if er.cpi_within_5d:
                parts.append("CPI within 5d")
            recommendation.event_risk_summary = " | ".join(parts)

        # V6: Stress test
        try:
            from src.risk.stress_test import compute_stress_test
            beta = bundle.fundamentals.beta if bundle.fundamentals.beta else 1.0
            recommendation.stress_test_result = compute_stress_test(
                symbol=bundle.symbol,
                current_price=bundle.price.current_price,
                sector=bundle.fundamentals.sector or "Technology",
                beta=beta,
                debt_to_equity=bundle.fundamentals.debt_to_equity,
                max_position_pct=risk_result.max_position_pct if risk_result else 5.0,
                portfolio_nav=self.config.get("stress_test", {}).get("portfolio_nav", 100_000),
            )
        except Exception as e:
            logger.debug(f"Stress test failed for {bundle.symbol}: {e}")

        # V6: Exit guidance (prospective — shows trailing stop & profit targets if entering now)
        # Not applicable to market indices (no individual position sizing / stop semantics).
        exit_cfg = self.config.get("exit_manager", {})
        if not is_idx:
            try:
                from datetime import date as _date
                from src.execution.exit_manager import PositionContext, compute_exit_recommendation
                history_df = getattr(bundle, "_history_df", None)
                if history_df is not None and bundle.technicals:
                    position = PositionContext(
                        symbol=bundle.symbol,
                        entry_price=bundle.price.current_price,
                        entry_date=_date.today().isoformat(),
                        entry_atr_pct=bundle.technicals.atr_pct,
                        max_hold_days=exit_cfg.get("max_hold_days", 60),
                    )
                    recommendation.exit_guidance = compute_exit_recommendation(
                        position=position,
                        current_price=bundle.price.current_price,
                        history_df=history_df,
                        technicals=bundle.technicals,
                        atr_trailing_multiplier=2.0,
                        profit_take_1=exit_cfg.get("profit_take_level1_pct", 10.0) / 100.0,
                        profit_take_2=exit_cfg.get("profit_take_level2_pct", 20.0) / 100.0,
                        iv_crush_threshold=exit_cfg.get("iv_crush_threshold", 0.60),
                    )
            except Exception as e:
                logger.debug(f"Exit guidance failed for {bundle.symbol}: {e}")

        logger.info(f"  FINAL: {recommendation.signal.value} ({recommendation.confidence:.0%})"
                    + (f" [Quant: {recommendation.quant_score:.0f}]" if recommendation.quant_score else ""))

        return recommendation

    def analyze_stock(
        self,
        symbol: str,
        company_name: str,
        on_progress=None,          # Optional[Callable[[str], None]]
        position_context=None,     # Optional[PositionContext]
        macro_briefing: Optional[str] = None,
    ) -> FinalRecommendation:
        # Delegate to workflow engine if enabled
        if self.config.get("workflow", {}).get("enabled", False):
            return self.analyze_stock_workflow(symbol, company_name, on_progress)

        bundle = self.fetch_data(symbol, company_name)
        # Attach runtime context (position + portfolio NAV) so agents can tailor advice.
        # Agents read these via `bundle._position_context` / `bundle._portfolio_nav`.
        bundle._position_context = position_context  # type: ignore[attr-defined]
        bundle._portfolio_nav = self._portfolio_nav()  # type: ignore[attr-defined]
        # Macro-RAG briefing (Markdown). Caller override wins; otherwise fetch once.
        briefing = macro_briefing if macro_briefing is not None else self._get_macro_briefing()
        bundle._macro_briefing = briefing  # type: ignore[attr-defined]
        return self._analyze_from_bundle(bundle, on_progress)

    def run(self) -> list[FinalRecommendation]:
        watchlist = self.config.get("watchlist", [])
        if not watchlist:
            logger.warning("Watchlist is empty — nothing to analyze")
            return []

        logger.info(f"Starting analysis for {len(watchlist)} stocks...")

        # Build macro briefing ONCE for the whole batch so every ticker shares
        # the same systemic-risk context (and we pay the I/O cost only once).
        briefing = self._get_macro_briefing()

        # Pass 1: Fetch all data with deferred ML scoring
        bundles: dict[str, StockAnalysisBundle] = {}
        for stock in watchlist:
            symbol = stock["symbol"]
            name = stock.get("name", "")
            try:
                bundles[symbol] = self.fetch_data(symbol, name, defer_ml=True)
            except Exception as e:
                logger.error(f"Failed to fetch data for {symbol}: {e}")

        # Pass 2: Batch ML scoring with cross-sectional rank normalization
        if bundles:
            self._apply_batch_ml_scores(list(bundles.values()))

        # Pass 3: Run agent analysis for each stock
        recommendations = []
        for stock in watchlist:
            symbol = stock["symbol"]
            if symbol not in bundles:
                continue
            try:
                bundles[symbol]._macro_briefing = briefing  # type: ignore[attr-defined]
                rec = self._analyze_from_bundle(bundles[symbol])
                recommendations.append(rec)
            except Exception as e:
                logger.error(f"Failed to analyze {symbol}: {e}")

        if recommendations:
            self.notifier.send_batch(recommendations)
            self.notifier.send_summary(recommendations)

        # Model drift health check (backfill realized returns + report)
        if self.drift_monitor:
            try:
                self.drift_monitor.backfill_realized_returns()
                health = self.drift_monitor.compute_health_report()
                if health["alerts"]:
                    for alert in health["alerts"]:
                        logger.warning(f"[DriftMonitor] {alert}")
            except Exception as e:
                logger.debug(f"Drift monitor health check failed: {e}")

        logger.info(f"Analysis complete. {len(recommendations)}/{len(watchlist)} stocks processed.")
        return recommendations

    def run_scan(self) -> list[ScannerResult]:
        from .data.scanner import MarketScanner
        scanner = MarketScanner(self.config)
        results = scanner.scan()
        if results:
            self.notifier.send_scanner_results(results)
        return results

    def run_scan_and_analyze(self) -> list[FinalRecommendation]:
        scan_results = self.run_scan()
        if not scan_results:
            logger.warning("Scanner returned no results")
            return []
        self.config["watchlist"] = [
            {"symbol": r.symbol, "name": r.company_name} for r in scan_results
        ]
        return self.run()
