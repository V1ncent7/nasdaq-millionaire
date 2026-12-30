"""Pydantic v2 schema validation for config/settings.yaml.

Catches misconfigurations at startup — typos, wrong types, missing required fields.
Usage:
    from src.config import load_and_validate_config
    config = load_and_validate_config("config/settings.yaml")

Returns a validated dict (same shape as yaml.safe_load output) so
all existing config dict access patterns remain unchanged.
"""
from __future__ import annotations

import os
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class ClaudeLLMConfig(BaseModel):
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = Field(default=4096, gt=0)


class VolcengineLLMConfig(BaseModel):
    model: str = "doubao-pro"
    max_tokens: int = Field(default=4096, gt=0)


class DeepSeekLLMConfig(BaseModel):
    model: str = "deepseek-v4-pro"
    max_tokens: int = Field(default=16384, gt=0)
    base_url: Optional[str] = None


LLMProviderName = Literal["claude", "volcengine", "deepseek"]


class LLMConfig(BaseModel):
    provider: LLMProviderName = "volcengine"
    claude: ClaudeLLMConfig = ClaudeLLMConfig()
    volcengine: VolcengineLLMConfig = VolcengineLLMConfig()
    deepseek: DeepSeekLLMConfig = DeepSeekLLMConfig()
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)


class WatchlistItem(BaseModel):
    symbol: str
    name: str

    @field_validator("symbol")
    @classmethod
    def symbol_upper(cls, v: str) -> str:
        return v.upper()


class DebateConfig(BaseModel):
    enabled: bool = False
    rounds: int = Field(default=3, ge=1, le=10)


class PhilosophyConfig(BaseModel):
    enabled: bool = False


class ScannerConfig(BaseModel):
    universe: str = "sp500"
    top_n: int = Field(default=10, ge=1, le=100)
    filters: list[str] = Field(default_factory=list)


class EnrichmentConfig(BaseModel):
    financials: bool = True
    institutional: bool = True
    analyst_intelligence: bool = True
    options: bool = True


class ScoringConfig(BaseModel):
    rsi_oversold: float = Field(default=30.0, ge=10.0, le=50.0)
    rsi_overbought: float = Field(default=70.0, ge=50.0, le=90.0)
    pe_cheap: float = Field(default=15.0, ge=5.0, le=30.0)
    pe_fair: float = Field(default=25.0, ge=10.0, le=50.0)
    pe_expensive: float = Field(default=50.0, ge=20.0, le=100.0)
    peg_undervalued: float = Field(default=1.0, ge=0.3, le=2.0)
    peg_fair: float = Field(default=1.5, ge=0.5, le=3.0)
    peg_overvalued: float = Field(default=3.0, ge=1.5, le=10.0)
    enrichment_weight: float = Field(default=0.15, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def ordering_sensible(self) -> "ScoringConfig":
        if self.rsi_oversold >= self.rsi_overbought:
            raise ValueError("rsi_oversold must be < rsi_overbought")
        if not (self.pe_cheap < self.pe_fair < self.pe_expensive):
            raise ValueError("pe_cheap < pe_fair < pe_expensive required")
        if not (self.peg_undervalued < self.peg_fair < self.peg_overvalued):
            raise ValueError("peg_undervalued < peg_fair < peg_overvalued required")
        return self


class BacktestConfig(BaseModel):
    lookback_years: int = Field(default=3, ge=1, le=20)
    hold_days: int = Field(default=20, ge=1, le=252)
    buy_threshold: float = Field(default=65.0, ge=50.0, le=100.0)
    sell_threshold: float = Field(default=35.0, ge=0.0, le=50.0)
    step_days: int = Field(default=5, ge=1, le=252)
    results_dir: str = "out/backtest"

    @model_validator(mode="after")
    def thresholds_sensible(self) -> "BacktestConfig":
        if self.buy_threshold <= self.sell_threshold:
            raise ValueError(
                f"buy_threshold ({self.buy_threshold}) must be > sell_threshold ({self.sell_threshold})"
            )
        return self


class MLConfig(BaseModel):
    enabled: bool = True
    model_path: str = "models/lgbm_alpha158.pkl"
    min_history_days: int = Field(default=120, ge=60)


class MacroConfig(BaseModel):
    enabled: bool = True


class ChartsConfig(BaseModel):
    enabled: bool = False
    style: str = "yahoo"
    indicators: list[str] = Field(default_factory=lambda: ["sma20", "sma50", "volume", "rsi"])


class SectorConfig(BaseModel):
    enabled: bool = True


class RiskDebateConfig(BaseModel):
    enabled: bool = False
    rounds: int = Field(default=1, ge=1, le=5)


class DualLLMConfig(BaseModel):
    enabled: bool = False
    deep_provider: LLMProviderName = "volcengine"


class MemoryConfig(BaseModel):
    enabled: bool = True
    dir: str = "data/memory"


class TechnicalAnalysisConfig(BaseModel):
    rsi_length: int = Field(default=14, ge=5, le=30)
    macd_fast: int = Field(default=12, ge=5)
    macd_slow: int = Field(default=26, ge=10)
    macd_signal: int = Field(default=9, ge=3)
    bb_length: int = Field(default=20, ge=10)
    bb_std: float = Field(default=2.0, ge=1.0, le=4.0)
    sma_short: int = Field(default=20, ge=5)
    sma_long: int = Field(default=50, ge=20)
    ema_short: int = Field(default=12, ge=5)
    ema_long: int = Field(default=26, ge=10)


class AnalysisConfig(BaseModel):
    history_period: str = "3mo"
    technical: TechnicalAnalysisConfig = TechnicalAnalysisConfig()
    news_days: int = Field(default=7, ge=1, le=30)


class ScheduleConfig(BaseModel):
    mode: Literal["once", "apscheduler"] = "once"
    cron_expression: str = "0 21 * * 1-5"
    timezone: str = "Asia/Shanghai"


class FeishuConfig(BaseModel):
    webhook_url_env: str = "FEISHU_WEBHOOK_URL"
    secret_env: str = "FEISHU_WEBHOOK_SECRET"


class WorkflowConfig(BaseModel):
    enabled: bool = False


class PipelineConfig(BaseModel):
    max_workers: int = Field(default=5, ge=1, le=20)


class WeightSet(BaseModel):
    technical: float = Field(ge=0.0, le=1.0)
    fundamental: float = Field(ge=0.0, le=1.0)
    sentiment: float = Field(ge=0.0, le=1.0)
    risk: float = Field(ge=0.0, le=1.0)
    debate: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def weights_sum_to_one(self) -> "WeightSet":
        total = self.technical + self.fundamental + self.sentiment + self.risk
        if self.debate is not None:
            total += self.debate
        if abs(total - 1.0) > 0.05:
            raise ValueError(f"Strategy weights must sum to ~1.0, got {total:.3f}")
        return self


class StrategyWeights(BaseModel):
    default: WeightSet
    bull: WeightSet
    bear: WeightSet
    with_debate: WeightSet


class SignalThresholds(BaseModel):
    strong_buy_quant: float = Field(default=65.0, ge=50.0, le=100.0)
    buy_quant: float = Field(default=55.0, ge=50.0, le=100.0)
    sell_quant: float = Field(default=40.0, ge=0.0, le=50.0)
    strong_sell_quant: float = Field(default=30.0, ge=0.0, le=50.0)


class ConfidenceConfig(BaseModel):
    ceiling: float = Field(default=0.90, ge=0.5, le=1.0)
    floor: float = Field(default=0.30, ge=0.0, le=0.5)


class RiskStrategyConfig(BaseModel):
    position_base: float = Field(default=5.0, ge=1.0, le=20.0)
    position_min: float = Field(default=1.0, ge=0.5)
    position_max: float = Field(default=8.0, le=20.0)


class StrategyConfig(BaseModel):
    weights: StrategyWeights
    signal_thresholds: SignalThresholds = SignalThresholds()
    confidence: ConfidenceConfig = ConfidenceConfig()
    risk: RiskStrategyConfig = RiskStrategyConfig()


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    file: str = "logs/nasdaq-millionaire.log"


class TradingLiveConfig(BaseModel):
    acknowledged: bool = False


class TradingPaperConfig(BaseModel):
    initial_cash: float = Field(default=100_000.0, gt=0)


class AutoExecuteConfig(BaseModel):
    enabled: bool = False
    min_confidence: float = Field(default=0.75, ge=0.5, le=1.0)
    allowed_signals: list[str] = Field(default_factory=lambda: ["STRONG_BUY", "STRONG_SELL"])
    confirmation_required: bool = True
    confirmation_ttl_minutes: int = Field(default=30, ge=1)


class TradingConfig(BaseModel):
    enabled: bool = False
    mode: Literal["paper", "live"] = "paper"
    paper: TradingPaperConfig = TradingPaperConfig()
    live: TradingLiveConfig = TradingLiveConfig()
    auto_execute: AutoExecuteConfig = AutoExecuteConfig()

    @model_validator(mode="after")
    def live_requires_acknowledgement(self) -> "TradingConfig":
        if self.mode == "live" and not self.live.acknowledged:
            raise ValueError(
                "Live trading requires trading.live.acknowledged = true in config. "
                "This is a deliberate safety gate."
            )
        return self


class AlertsConfig(BaseModel):
    daily_loss_pct: float = Field(default=2.0, ge=0.1, le=20.0)
    max_drawdown_pct: float = Field(default=5.0, ge=0.1, le=50.0)
    concentration_pct: float = Field(default=35.0, ge=5.0, le=100.0)
    feishu_enabled: bool = False


class RiskLimitsConfig(BaseModel):
    max_position_pct: float = Field(default=10.0, ge=1.0, le=100.0)
    max_daily_loss_pct: float = Field(default=2.0, ge=0.1, le=20.0)
    max_drawdown_pct: float = Field(default=5.0, ge=0.5, le=50.0)
    max_daily_orders: int = Field(default=20, ge=1, le=500)


# ---------------------------------------------------------------------------
# Root config model
# ---------------------------------------------------------------------------

class AppConfig(BaseModel):
    llm: LLMConfig = LLMConfig()
    watchlist: list[WatchlistItem] = Field(default_factory=list)
    language: Literal["en", "zh", "both"] = "en"
    debate: DebateConfig = DebateConfig()
    philosophy: PhilosophyConfig = PhilosophyConfig()
    scanner: ScannerConfig = ScannerConfig()
    enrichment: EnrichmentConfig = EnrichmentConfig()
    scoring: ScoringConfig = ScoringConfig()
    backtest: BacktestConfig = BacktestConfig()
    ml: MLConfig = MLConfig()
    macro: MacroConfig = MacroConfig()
    charts: ChartsConfig = ChartsConfig()
    sector: SectorConfig = SectorConfig()
    risk_debate: RiskDebateConfig = RiskDebateConfig()
    dual_llm: DualLLMConfig = DualLLMConfig()
    memory: MemoryConfig = MemoryConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    feishu: FeishuConfig = FeishuConfig()
    feishu_bot: dict = Field(default_factory=dict)
    workflow: WorkflowConfig = WorkflowConfig()
    pipeline: PipelineConfig = PipelineConfig()
    strategy: StrategyConfig
    logging: LoggingConfig = LoggingConfig()
    trading: TradingConfig = TradingConfig()
    alerts: AlertsConfig = AlertsConfig()
    risk_limits: RiskLimitsConfig = RiskLimitsConfig()
    # broker/database/api passed through as-is for flexibility
    broker: dict = Field(default_factory=dict)
    database: dict = Field(default_factory=dict)
    api: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_validate_config(config_path: str = "config/settings.yaml") -> dict:
    """Load, validate, and return config as a plain dict.

    Raises ValueError with a clear message if the config is invalid.
    Return type is dict so all existing dict-access code is unchanged.
    """
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    try:
        validated = AppConfig.model_validate(raw)
    except Exception as e:
        raise ValueError(
            f"Configuration validation failed in {config_path}:\n{e}"
        ) from e

    return validated.model_dump()
