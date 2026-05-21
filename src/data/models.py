from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Signal(str, Enum):
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"


# ---------------------------------------------------------------------------
# Data fetcher output models
# ---------------------------------------------------------------------------

class PriceData(BaseModel):
    symbol: str
    current_price: float
    previous_close: float
    change_pct: float
    high_52w: float
    low_52w: float
    volume: int
    avg_volume: int
    history_csv: str = Field(description="Last 60 trading days as CSV for LLM context")


class FundamentalData(BaseModel):
    symbol: str
    market_cap: Optional[float] = None
    trailing_pe: Optional[float] = None
    forward_pe: Optional[float] = None
    price_to_book: Optional[float] = None
    dividend_yield: Optional[float] = None
    beta: Optional[float] = None
    trailing_eps: Optional[float] = None
    forward_eps: Optional[float] = None
    revenue_growth: Optional[float] = None
    earnings_growth: Optional[float] = None
    profit_margins: Optional[float] = None
    return_on_equity: Optional[float] = None
    debt_to_equity: Optional[float] = None
    free_cashflow: Optional[float] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    analyst_target_mean: Optional[float] = None
    analyst_recommendation: Optional[str] = None
    # Quarterly financial history (most recent 5 quarters)
    quarterly_financials: Optional[str] = Field(
        default=None,
        description="Formatted quarterly financial comparison table",
    )
    # V3: Institutional & insider data
    institutional_pct: Optional[float] = Field(
        default=None, description="% of shares held by institutions",
    )
    short_pct_float: Optional[float] = Field(
        default=None, description="Short interest as % of float",
    )
    insider_buys_6m: Optional[int] = Field(
        default=None, description="Insider buy transactions in last 6 months",
    )
    insider_sells_6m: Optional[int] = Field(
        default=None, description="Insider sell transactions in last 6 months",
    )
    insider_net_summary: Optional[str] = Field(
        default=None, description="Brief summary of recent insider activity",
    )


class TechnicalIndicators(BaseModel):
    symbol: str
    current_price: float
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    ema_12: Optional[float] = None
    ema_26: Optional[float] = None
    # Tier 2 — expanded indicator set
    atr_14: Optional[float] = Field(default=None, description="Average True Range (14)")
    atr_pct: Optional[float] = Field(default=None, description="ATR as % of price (normalised volatility)")
    stoch_rsi_k: Optional[float] = Field(default=None, description="Stochastic RSI %%K (0-100)")
    stoch_rsi_d: Optional[float] = Field(default=None, description="Stochastic RSI %%D (signal line)")
    obv: Optional[float] = Field(default=None, description="On-Balance Volume (current)")
    obv_trend: Optional[str] = Field(default=None, description="OBV trend: rising | falling | flat")
    mfi_14: Optional[float] = Field(default=None, description="Money Flow Index (14)")
    vwap: Optional[float] = Field(default=None, description="Volume-Weighted Avg Price (rolling 20d)")
    keltner_upper: Optional[float] = Field(default=None, description="Keltner Channel Upper Band")
    keltner_lower: Optional[float] = Field(default=None, description="Keltner Channel Lower Band")
    rsi_divergence: Optional[str] = Field(default=None, description="RSI divergence: bullish | bearish")
    macd_divergence: Optional[str] = Field(default=None, description="MACD divergence: bullish | bearish")
    # Trend gate: 200-day SMA for long-term trend filter
    sma_200: Optional[float] = Field(default=None, description="200-day Simple Moving Average")
    sma_200_prev: Optional[float] = Field(default=None, description="200-day SMA from 5 bars ago (slope proxy)")
    # Price momentum factors (OHLCV-only — no look-ahead; strongest academic alpha source)
    mom_1m: Optional[float] = Field(default=None, description="1-month (21-bar) price return as fraction (e.g. 0.05 = +5%)")
    mom_6m: Optional[float] = Field(default=None, description="6-month (126-bar) price return as fraction")
    mom_12m: Optional[float] = Field(default=None, description="12-month (252-bar) price return as fraction")


class SentimentData(BaseModel):
    fear_greed_score: Optional[float] = None
    fear_greed_rating: Optional[str] = None
    news_headlines: list[str] = Field(default_factory=list)
    news_sentiment_summary: str = "no data"


class MacroData(BaseModel):
    fed_funds_rate: Optional[float] = None
    cpi_yoy: Optional[float] = None
    unemployment: Optional[float] = None
    gdp_growth: Optional[float] = None
    ten_year_yield: Optional[float] = None
    vix: Optional[float] = None
    fetched_at: datetime = Field(default_factory=datetime.now)


# ---------------------------------------------------------------------------
# Macro Context (RAG layer) — extends MacroData with 30-day trends + headlines
# ---------------------------------------------------------------------------

class MacroSeries(BaseModel):
    """Single macro indicator with current value and 30-day trend."""
    name: str
    current: Optional[float] = None
    prior_30d: Optional[float] = None
    change_30d_abs: Optional[float] = Field(
        default=None, description="current - prior_30d (absolute units)",
    )
    change_30d_pct: Optional[float] = Field(
        default=None, description="(current - prior_30d) / |prior_30d| as fraction",
    )
    trend: Optional[str] = Field(
        default=None, description="rising | falling | flat",
    )
    source: Optional[str] = Field(
        default=None, description="yfinance | fred | derived",
    )


class MacroHeadline(BaseModel):
    """Single macro / market headline with provenance."""
    title: str
    source: Optional[str] = None
    published_at: Optional[str] = Field(
        default=None, description="ISO timestamp when available",
    )
    url: Optional[str] = None
    summary: Optional[str] = None


class MacroContext(BaseModel):
    """Daily macro briefing payload for LLM agents.

    Non-breaking addition alongside `MacroData`. Agents receive the briefing
    via `src/rag/context_builder.py` as Markdown, but the raw structure is
    preserved here for downstream programmatic use (risk scaling, regime
    overrides, dashboards).
    """
    vix: Optional[MacroSeries] = None
    dgs10: Optional[MacroSeries] = Field(
        default=None, description="10-Year Treasury constant-maturity yield (%)",
    )
    dgs2: Optional[MacroSeries] = Field(
        default=None, description="2-Year Treasury yield (%)",
    )
    spread_10y2y: Optional[MacroSeries] = Field(
        default=None,
        description="10Y - 2Y yield spread (pp); negative = curve inversion",
    )
    headlines: list[MacroHeadline] = Field(default_factory=list)
    stress_level: str = Field(
        default="NORMAL",
        description="NORMAL | ELEVATED | HIGH — rule-based aggregation of VIX + curve",
    )
    stress_reasons: list[str] = Field(default_factory=list)
    data_quality: str = Field(
        default="empty",
        description="full | partial | empty — share of indicators populated",
    )
    fetched_at: datetime = Field(default_factory=datetime.now)


class EarningsInfo(BaseModel):
    symbol: str
    next_earnings_date: Optional[datetime] = None
    days_until_earnings: Optional[int] = None
    is_warning: bool = False


# ---------------------------------------------------------------------------
# Enrichment data models (V4 — yfinance deep data)
# ---------------------------------------------------------------------------

class BalanceSheetData(BaseModel):
    """Key balance sheet ratios and metrics."""
    current_ratio: Optional[float] = None
    quick_ratio: Optional[float] = None
    cash_ratio: Optional[float] = None
    total_debt: Optional[float] = None
    total_cash: Optional[float] = None
    working_capital: Optional[float] = None
    formatted_table: Optional[str] = Field(
        default=None, description="Formatted balance sheet table for LLM context",
    )


class CashFlowData(BaseModel):
    """Cash flow quality metrics."""
    operating_cf: Optional[float] = None
    capex: Optional[float] = None
    fcf: Optional[float] = None
    fcf_trend: Optional[str] = Field(
        default=None, description="improving / stable / declining",
    )
    ocf_to_net_income: Optional[float] = Field(
        default=None, description="Operating CF / Net Income — quality ratio, >1 = high quality",
    )
    capex_to_revenue: Optional[float] = Field(
        default=None, description="CapEx / Revenue — capital intensity",
    )
    buyback_amount: Optional[float] = None
    dividend_paid: Optional[float] = None
    formatted_table: Optional[str] = Field(
        default=None, description="Formatted cash flow table for LLM context",
    )


class FinancialStatements(BaseModel):
    """Combined balance sheet, cash flow, and dividend analysis."""
    symbol: str
    balance_sheet: Optional[BalanceSheetData] = None
    cash_flow: Optional[CashFlowData] = None
    dividend_history_summary: Optional[str] = Field(
        default=None, description="Dividend payment history and sustainability assessment",
    )


class InstitutionalHolder(BaseModel):
    """Single institutional or mutual fund holder."""
    name: str
    shares: Optional[int] = None
    pct_held: Optional[float] = None
    value: Optional[float] = None
    date_reported: Optional[str] = None


class InsiderRosterEntry(BaseModel):
    """Single insider on the roster."""
    name: str
    title: Optional[str] = None
    shares_held: Optional[int] = None
    latest_transaction: Optional[str] = None
    latest_date: Optional[str] = None


class InstitutionalData(BaseModel):
    """Detailed institutional, mutual fund, and insider holdings."""
    symbol: str
    top_institutions: list[InstitutionalHolder] = Field(default_factory=list)
    top_mutual_funds: list[InstitutionalHolder] = Field(default_factory=list)
    insider_roster: list[InsiderRosterEntry] = Field(default_factory=list)
    major_holders_summary: Optional[str] = Field(
        default=None, description="Breakdown of holder types",
    )
    formatted_summary: Optional[str] = Field(
        default=None, description="LLM-ready summary of all holdings data",
    )


class EarningsSurprise(BaseModel):
    """Single earnings surprise entry."""
    date: Optional[str] = None
    estimated_eps: Optional[float] = None
    actual_eps: Optional[float] = None
    surprise_pct: Optional[float] = None


class UpgradeDowngrade(BaseModel):
    """Single analyst upgrade/downgrade event."""
    date: Optional[str] = None
    firm: Optional[str] = None
    action: Optional[str] = None
    from_grade: Optional[str] = None
    to_grade: Optional[str] = None


class AnalystIntelligence(BaseModel):
    """Aggregated analyst intelligence: revisions, surprises, upgrades."""
    symbol: str
    eps_revisions_summary: Optional[str] = Field(
        default=None, description="Direction of EPS estimate revisions",
    )
    earnings_surprises: list[EarningsSurprise] = Field(default_factory=list)
    beat_rate: Optional[float] = Field(
        default=None, description="% of quarters that beat estimates (0-100)",
    )
    avg_surprise_pct: Optional[float] = Field(
        default=None, description="Average EPS surprise percentage",
    )
    upgrades_downgrades: list[UpgradeDowngrade] = Field(default_factory=list)
    net_upgrades_90d: Optional[int] = Field(
        default=None, description="Net upgrades minus downgrades in last 90 days",
    )
    recommendations_dist: Optional[dict] = Field(
        default=None, description="Distribution: {strongBuy, buy, hold, sell, strongSell}",
    )
    formatted_summary: Optional[str] = Field(
        default=None, description="LLM-ready summary of analyst intelligence",
    )


class OptionsSnapshot(BaseModel):
    """Options market sentiment snapshot."""
    symbol: str
    put_call_ratio_oi: Optional[float] = Field(
        default=None, description="Put/Call ratio by open interest",
    )
    put_call_ratio_volume: Optional[float] = Field(
        default=None, description="Put/Call ratio by volume",
    )
    atm_iv: Optional[float] = Field(
        default=None, description="At-the-money implied volatility",
    )
    iv_percentile_proxy: Optional[float] = Field(
        default=None, description="IV vs 30-day historical vol (>1 = elevated)",
    )
    max_pain: Optional[float] = Field(
        default=None, description="Max pain price for nearest expiry",
    )
    unusual_activity: list[str] = Field(
        default_factory=list, description="Notable unusual options activity",
    )
    formatted_summary: Optional[str] = Field(
        default=None, description="LLM-ready options sentiment summary",
    )


# ---------------------------------------------------------------------------
# ML Scoring model (Tier 4)
# ---------------------------------------------------------------------------

class MLScore(BaseModel):
    """ML-based prediction score from LightGBM trained on Alpha158-style features."""
    symbol: str
    ml_score: float = Field(default=50.0, description="0-100 bullish score from ML model")
    predicted_direction: str = Field(
        default="neutral", description="bullish | bearish | neutral",
    )
    probability_up: Optional[float] = Field(
        default=None, description="Model probability of 20d positive return (0-1)",
    )
    features_computed: int = Field(default=0, description="Number of valid features used")
    model_available: bool = Field(default=False, description="Whether a trained model was loaded")
    model_version: str = Field(default="lgbm_alpha158_v1", description="Model version identifier")
    # V6 additions — prediction uncertainty & residual alpha
    prediction_uncertainty: float = Field(
        default=0.0, description="Std dev across horizon predictions (high = disagreement)",
    )
    residual_alpha_score: Optional[float] = Field(
        default=None, description="ML score minus market beta contribution (pure alpha signal)",
    )


# ---------------------------------------------------------------------------
# Backtesting models (Tier 5)
# ---------------------------------------------------------------------------

class BacktestSignal(BaseModel):
    """Single signal generated during backtesting."""
    date: str
    symbol: str
    signal: str
    quant_score: float
    price_at_signal: float
    forward_return_20d: Optional[float] = None
    correct: Optional[bool] = None


class BacktestSummary(BaseModel):
    """Per-symbol backtest performance summary."""
    symbol: str
    n_signals: int
    n_buy_signals: int
    n_sell_signals: int
    accuracy_pct: Optional[float] = None        # binary: correct direction %
    avg_return_pct: Optional[float] = None
    win_rate_pct: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    max_drawdown_pct: Optional[float] = None
    ic_score: Optional[float] = Field(
        default=None, description="Information Coefficient (rank corr of score vs return)",
    )
    # Magnitude-weighted metrics (better than binary accuracy)
    avg_buy_return_pct: Optional[float] = Field(
        default=None, description="Mean forward return on BUY signals (cost-adjusted)"
    )
    avg_sell_return_pct: Optional[float] = Field(
        default=None, description="Mean forward return on SELL signals (negative = correct)"
    )
    precision_at_k_pct: Optional[float] = Field(
        default=None, description="Mean return of top-K scoring BUY signals (K=5)"
    )
    hit_rate_by_decile: Optional[dict] = Field(
        default=None, description="Win rate per score decile {decile_label: win_rate}"
    )


class BacktestResult(BaseModel):
    """Full backtest result set."""
    start_date: str
    end_date: str
    hold_days: int
    universe: list[str]
    signals: list[BacktestSignal] = Field(default_factory=list)
    summaries: list[BacktestSummary] = Field(default_factory=list)
    overall_accuracy_pct: Optional[float] = None
    overall_avg_return_pct: Optional[float] = None
    overall_ic: Optional[float] = None
    # Magnitude-weighted aggregate metrics
    overall_avg_buy_return_pct: Optional[float] = Field(
        default=None, description="Cost-adjusted mean return across all BUY signals"
    )
    overall_precision_at_5_pct: Optional[float] = Field(
        default=None, description="Mean return of top-5 scoring signals per symbol"
    )
    generated_at: datetime = Field(default_factory=datetime.now)


# ---------------------------------------------------------------------------
# Agent output models
# ---------------------------------------------------------------------------

class AgentAnalysis(BaseModel):
    agent_name: str = ""
    signal: Signal
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    key_factors: list[str]


class RiskAssessment(BaseModel):
    agent_name: str = "risk_manager"
    risk_level: str = Field(description="LOW / MEDIUM / HIGH")
    max_position_pct: float = Field(description="Suggested max portfolio allocation 1-10%")
    stop_loss_pct: float = Field(description="Suggested stop-loss percentage")
    risk_reward_ratio: float
    key_risks: list[str]
    reasoning: str


class DebateArgument(BaseModel):
    position: str = ""
    arguments: list[str]
    evidence: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    # R2+ rebuttal contract — None in the opening round, required after.
    # Forces each side to engage the opponent rather than restate its case.
    addressed_opponent_point: Optional[str] = Field(
        default=None,
        description=(
            "Verbatim or paraphrased opponent point this round addresses. "
            "Required in R2+; None in R1. Empty string is invalid — pick one."
        ),
    )
    addressed_action: Optional[str] = Field(
        default=None,
        description=(
            "How the cited opponent point is handled: 'rebut' (counter with "
            "new evidence) or 'concede' (acknowledge and lower own confidence "
            "on the related claim). Required in R2+."
        ),
    )


class DebateResult(BaseModel):
    bull_case: DebateArgument
    bear_case: DebateArgument
    verdict: str = Field(description="bull_wins / bear_wins / balanced")
    verdict_reasoning: str
    verdict_confidence: float = Field(ge=0.0, le=1.0)
    key_contention_points: list[str]
    # Confidence trajectory across rounds — populated by DebateManager after
    # the loop. Negative = side conceded ground; large absolute value on one
    # side = that side dominated; small absolute on both = balanced debate.
    bull_confidence_shift: float = Field(
        default=0.0, ge=-1.0, le=1.0,
        description="bull last-round confidence minus first-round confidence",
    )
    bear_confidence_shift: float = Field(
        default=0.0, ge=-1.0, le=1.0,
        description="bear last-round confidence minus first-round confidence",
    )


class RiskDebateArgument(BaseModel):
    position: str = Field(description="aggressive / conservative / neutral")
    arguments: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class RiskDebateResult(BaseModel):
    aggressive_case: RiskDebateArgument
    conservative_case: RiskDebateArgument
    neutral_case: RiskDebateArgument
    final_risk_level: str = Field(description="LOW / MEDIUM / HIGH")
    max_position_pct: float = Field(description="Suggested max portfolio allocation 1-10%")
    stop_loss_pct: float = Field(description="Suggested stop-loss percentage")
    risk_reward_ratio: float
    key_risks: list[str]
    reasoning: str


class TradeMemoryEntry(BaseModel):
    symbol: str
    trade_date: str
    signal: str
    confidence: float
    price_at_signal: float
    price_after: Optional[float] = None
    return_pct: Optional[float] = None
    reflection: str = ""
    lessons: list[str] = Field(default_factory=list)
    agent_reflections: dict[str, str] = Field(default_factory=dict, description="Per-agent role reflections")


class PhilosophyAnalysis(BaseModel):
    """Output from a named investor philosophy agent."""
    philosopher: str = Field(description="Name of the investment philosophy")
    signal: Signal
    confidence: float = Field(ge=0.0, le=1.0)
    investment_thesis: str = Field(description="Core thesis in 2-3 sentences")
    key_factors: list[str] = Field(description="3-5 factors from this philosophy's lens")
    would_buy_at: Optional[float] = Field(
        default=None, description="Price this philosopher would consider buying at",
    )
    reasoning: str


class PhilosophyDebateResult(BaseModel):
    """Aggregated result from all philosophy agents."""
    analyses: list[PhilosophyAnalysis]
    consensus_signal: Optional[str] = Field(
        default=None, description="Where philosophies agree, if they do",
    )
    key_disagreements: list[str] = Field(
        default_factory=list,
        description="Where philosophies fundamentally disagree",
    )
    synthesis: str = Field(description="Overall synthesis of all perspectives")


class SectorComparison(BaseModel):
    target_symbol: str = ""
    sector: str = ""
    peers: list[str] = Field(default_factory=list)
    relative_valuation: str = Field(description="undervalued / fairly_valued / overvalued")
    relative_momentum: str = Field(description="outperforming / inline / underperforming")
    key_differences: list[str]
    reasoning: str


class ScannerResult(BaseModel):
    symbol: str
    company_name: str = ""
    current_price: float
    change_pct: float
    volume_ratio: float
    rsi_14: Optional[float] = None
    filter_tags: list[str] = Field(default_factory=list)
    scan_score: float = 0.0          # weighted signal quality score for ranking


class FinalRecommendation(BaseModel):
    symbol: str
    company_name: str
    current_price: float
    signal: Signal
    confidence: float = Field(ge=0.0, le=1.0)
    price_target: Optional[float] = Field(
        default=None, description="Midpoint 12-month price target (legacy / point estimate)",
    )
    price_target_low: Optional[float] = Field(
        default=None, description="Conservative end of 12-month target range",
    )
    price_target_high: Optional[float] = Field(
        default=None, description="Bullish end of 12-month target range",
    )
    technical_summary: str
    fundamental_summary: str
    sentiment_summary: str
    risk_assessment: RiskAssessment
    catalysts: list[str]
    generated_at: datetime = Field(default_factory=datetime.now)
    # Position-aware action (drives operator UI badges)
    action_advice: Optional[str] = Field(
        default=None,
        description="Position-state-aware action: ADD | HOLD | TRIM | EXIT | NEW_BUY | WAIT",
    )
    # Quant-LLM conflict self-report (filled by strategist; validated by conflict detector)
    conflict_with_quant: bool = Field(
        default=False,
        description="Strategist flags that LLM conclusion materially diverges from quant action",
    )
    conflict_reason: Optional[str] = Field(
        default=None,
        description="One-sentence explanation of which side was chosen and why",
    )
    divergence_note: Optional[str] = Field(
        default=None,
        description=(
            "Retail-friendly plain-language explanation of the quant-LLM "
            "divergence. MUST be populated when conflict_with_quant=True. "
            "Must NOT reference technical terms (MACD/RSI/NAV/beta/PEG/etc.) "
            "— use phrases like '底层算法' / '机器监控' instead of 'quant score'."
        ),
    )
    # V2 additions
    debate_summary: Optional[str] = None
    sector_summary: Optional[str] = None
    earnings_warning: Optional[str] = None
    chart_path: Optional[str] = None
    beginner_advice: Optional[str] = None
    # V3 additions
    quant_score: Optional[float] = Field(
        default=None, description="Overall quantitative score 0-100",
    )
    quant_summary: Optional[str] = Field(
        default=None, description="Quantitative score breakdown",
    )
    market_regime: Optional[str] = Field(
        default=None, description="Current market regime context",
    )
    philosophy_summary: Optional[str] = Field(
        default=None, description="Named investor philosophy analysis synthesis",
    )
    # V6 additions — enhanced analytics
    signal_dynamics_summary: Optional[str] = Field(
        default=None, description="Signal velocity, acceleration, and regime summary",
    )
    cross_asset_summary: Optional[str] = Field(
        default=None, description="Cross-asset context (DXY, sector RS, credit, Cu/Au)",
    )
    event_risk_summary: Optional[str] = Field(
        default=None, description="Event risk quantification (earnings, FOMC, CPI)",
    )
    days_until_earnings: Optional[int] = Field(
        default=None, description="Calendar days until next earnings announcement",
    )
    stress_test_result: Optional["StressTestResult"] = Field(
        default=None, description="Scenario stress test results",
    )
    exit_guidance: Optional["ExitRecommendation"] = Field(
        default=None, description="Dynamic exit recommendation for open positions",
    )


# ---------------------------------------------------------------------------
# V6 — Signal Dynamics, Cross-Asset, Event Risk, Exit, Stress Test models
# ---------------------------------------------------------------------------

class SignalDynamics(BaseModel):
    """Signal velocity, acceleration, consensus, and regime classification."""
    score_delta_5d: float = Field(description="Quant score change over last 5 bars")
    score_acceleration: float = Field(description="Delta of delta (2nd derivative)")
    consensus_count: int = Field(description="Dimensions (of 11) aligned in signal direction")
    rsi_delta_5d: float = Field(description="RSI change over 5 bars")
    macd_hist_slope: float = Field(description="Slope of MACD histogram over 3 bars")
    momentum_accelerating: bool = Field(description="score_delta > 0 AND acceleration > 0")
    regime_of_signal: str = Field(description="breakout | continuation | exhaustion | neutral")
    threshold_freshness_days: int = Field(description="Bars since quant crossed 65/35")
    dynamics_score: float = Field(description="0-100 composite signal dynamics score")


class CrossAssetContext(BaseModel):
    """Cross-asset intelligence: DXY, sector RS, credit spread, Cu/Au ratio."""
    dxy_roc_20: Optional[float] = Field(
        default=None, description="DXY 20d return (negative = USD weakening = tailwind)",
    )
    sector_etf: str = Field(description="Sector ETF ticker (e.g. XLK)")
    sector_roc_20: Optional[float] = Field(
        default=None, description="Sector ETF 20d return",
    )
    sector_rs_score: float = Field(description="0-100 sector relative strength score")
    credit_spread_proxy: Optional[float] = Field(
        default=None, description="HYG/IEI price ratio 20d change (rising = tightening = bullish)",
    )
    copper_gold_ratio: Optional[float] = Field(
        default=None, description="CPER/GLD ratio level (growth proxy)",
    )
    copper_gold_roc_20: Optional[float] = Field(
        default=None, description="Cu/Au 20d change",
    )
    cross_asset_score: float = Field(description="0-100 composite tailwind score")


class EventRisk(BaseModel):
    """Event risk quantification: earnings gaps, implied move, macro calendar."""
    days_until_earnings: Optional[int] = None
    historical_earnings_gaps: list[float] = Field(
        default_factory=list, description="Past 8 earnings absolute % gaps",
    )
    avg_earnings_gap_pct: float = Field(default=0.0, description="Mean absolute gap")
    max_earnings_gap_pct: float = Field(default=0.0, description="Worst historical gap")
    implied_move_pct: Optional[float] = Field(
        default=None, description="ATM straddle implied move as %",
    )
    realized_vs_implied: Optional[float] = Field(
        default=None, description="Realized HV / implied move (>1 = options cheap)",
    )
    fomc_within_5d: bool = False
    cpi_within_5d: bool = False
    event_risk_score: float = Field(
        default=100.0, description="0-100 (100 = no near-term event risk)",
    )


class ExitRecommendation(BaseModel):
    """Dynamic exit recommendation for open positions."""
    symbol: str
    entry_price: float
    entry_date: str
    current_price: float
    entry_atr_pct: Optional[float] = Field(
        default=None, description="ATR% at entry for IV crush comparison",
    )
    trailing_stop_price: float = Field(description="2x ATR below recent high")
    trailing_stop_pct: float = Field(description="Distance from current price to stop")
    time_stop_triggered: bool = Field(description="Held > max_hold_days with < threshold return")
    profit_take_level: str = Field(description="NONE | PARTIAL_THIRD | HALF | FULL")
    iv_crush_exit: bool = Field(description="Current ATR% < 60% of entry ATR%")
    hold_days: int
    unrealized_pnl_pct: float
    recommendation: str = Field(description="HOLD | TIGHTEN_STOP | TAKE_PARTIAL | EXIT")
    reasoning: str


class StressTestScenario(BaseModel):
    """Single stress test scenario result."""
    name: str
    description: str
    rate_shock_bps: float = Field(description="Interest rate shock in basis points")
    market_decline_pct: float = Field(description="Market decline percentage")
    beta: float
    estimated_impact_pct: float = Field(description="Estimated stock price impact")
    additional_factors: dict[str, float] = Field(
        default_factory=dict, description="Sector premium, leverage amplifier",
    )


class StressTestResult(BaseModel):
    """Scenario stress testing results."""
    symbol: str
    current_price: float
    beta: float
    scenarios: list[StressTestScenario]
    worst_case_impact_pct: float = Field(description="Max loss across scenarios")
    expected_shortfall_pct: float = Field(description="Mean of worst 2 scenarios")
    risk_budget_used_pct: float = Field(
        description="If max position deployed, % of NAV at risk in worst case",
    )
    stress_score: float = Field(description="0-100 (100 = withstands scenarios well)")


# ---------------------------------------------------------------------------
# Position context — injected into bundle so agents see the operator's reality
# ---------------------------------------------------------------------------

class PositionContext(BaseModel):
    """Runtime position snapshot for a stock under analysis.

    Injected as `bundle._position_context` by the pipeline. Agents prepend a
    CONTEXT ANCHORS block to their prompts so LLMs tailor advice to existing
    vs new positions instead of defaulting to generic DCA entry guidance.
    """

    state: str = Field(
        description="NEW_ENTRY | EXISTING_PROFIT | EXISTING_LOSS | EXISTING_FLAT",
    )
    tier: Optional[str] = Field(
        default=None, description="core (can add) | watch (trigger-only)",
    )
    shares: Optional[float] = Field(default=None, description="Current share count (0 for NEW_ENTRY)")
    avg_cost: Optional[float] = Field(default=None, description="Dollar-weighted average cost basis")
    cost_dd: Optional[float] = Field(
        default=None,
        description="(price - avg_cost) / avg_cost as a fraction (e.g. 0.198 = +19.8%)",
    )
    current_pct_of_nav: Optional[float] = Field(
        default=None, description="Market value of this position / portfolio NAV (fraction)",
    )
    entry_date: Optional[str] = Field(default=None, description="ISO date of initial entry")


# ---------------------------------------------------------------------------
# Composite bundle passed to agents
# ---------------------------------------------------------------------------

class StockAnalysisBundle(BaseModel):
    symbol: str
    company_name: str
    price: PriceData
    fundamentals: FundamentalData
    technicals: TechnicalIndicators
    sentiment: SentimentData
    # V2 additions
    macro: Optional[MacroData] = None
    earnings: Optional[EarningsInfo] = None
    weekly_technicals: Optional[TechnicalIndicators] = None
    # V4 additions — enrichment data
    financial_statements: Optional[FinancialStatements] = None
    institutional: Optional[InstitutionalData] = None
    analyst_intel: Optional[AnalystIntelligence] = None
    options: Optional[OptionsSnapshot] = None
    # V5 additions — ML scoring (Tier 4)
    ml_score: Optional[MLScore] = None
    # V6 additions — enhanced analytics
    signal_dynamics: Optional[SignalDynamics] = None
    cross_asset: Optional[CrossAssetContext] = None
    event_risk_detail: Optional[EventRisk] = None
