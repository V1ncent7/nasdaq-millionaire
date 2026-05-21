"""Bilingual (EN/ZH) template system for Nasdaq Millionaire."""

from enum import Enum


class Language(str, Enum):
    EN = "en"
    ZH = "zh"


TEMPLATES: dict[str, dict[Language, str]] = {
    # Card structure
    "card_title": {
        Language.EN: "{emoji} {symbol} — {signal} ({confidence})",
        Language.ZH: "{emoji} {symbol} — {signal_zh} ({confidence})",
    },
    "summary_title": {
        Language.EN: "Nasdaq Millionaire — Daily Report",
        Language.ZH: "纳斯达克百万富翁 — 每日报告",
    },
    "scanner_title": {
        Language.EN: "Market Scanner Results",
        Language.ZH: "市场扫描结果",
    },
    # Section headers
    "technical_header": {Language.EN: "Technical Analysis", Language.ZH: "技术分析"},
    "fundamental_header": {Language.EN: "Fundamental Analysis", Language.ZH: "基本面分析"},
    "sentiment_header": {Language.EN: "Sentiment", Language.ZH: "市场情绪"},
    "risk_header": {Language.EN: "Risk Assessment: {level}", Language.ZH: "风险评估: {level}"},
    "catalysts_header": {Language.EN: "Catalysts & Watchpoints", Language.ZH: "催化剂与关注点"},
    "debate_header": {Language.EN: "Bull/Bear Debate", Language.ZH: "多空辩论"},
    "sector_header": {Language.EN: "Sector Comparison", Language.ZH: "板块对比"},
    "advice_header": {Language.EN: "What Should I Do?", Language.ZH: "我该怎么做？"},
    "price_header": {Language.EN: "Price Overview", Language.ZH: "价格概览"},
    "analysis_header": {Language.EN: "AI Analysis Summary", Language.ZH: "AI分析摘要"},
    "earnings_warning": {
        Language.EN: "Earnings in {days} days ({date})",
        Language.ZH: "距财报发布还有{days}天 ({date})",
    },
    # Progress messages (bot/pipeline)
    "progress_data_fetched": {
        Language.EN: "📥 **{symbol}** data fetched · Price ${price} ({change}%)\n🤖 Running technical · fundamental · sentiment analysts...",
        Language.ZH: "📥 **{symbol}** 数据获取完成 · 当前价 ${price} ({change}%)\n🤖 正在运行技术面 · 基本面 · 情绪三大分析师...",
    },
    "progress_analysts_done": {
        Language.EN: "✅ Analysts complete ({signals})\n🧠 Synthesizing final recommendation...",
        Language.ZH: "✅ 分析师完成 ({signals})\n🧠 正在综合研判，生成最终建议...",
    },
    "progress_workflow_step": {
        Language.EN: "⚙️ Running {step_name}...",
        Language.ZH: "⚙️ 正在执行 {step_name}...",
    },
    # Disclaimer
    "disclaimer": {
        Language.EN: "AI-generated analysis for informational purposes only. Not financial advice. Always do your own research.",
        Language.ZH: "本分析由AI生成，仅供参考，不构成投资建议。投资有风险，入市需谨慎。",
    },
    # Signal translations
    "STRONG_BUY": {Language.EN: "STRONG BUY", Language.ZH: "强烈买入"},
    "BUY": {Language.EN: "BUY", Language.ZH: "买入"},
    "HOLD": {Language.EN: "HOLD", Language.ZH: "持有"},
    "SELL": {Language.EN: "SELL", Language.ZH: "卖出"},
    "STRONG_SELL": {Language.EN: "STRONG SELL", Language.ZH: "强烈卖出"},
    # Risk levels
    "LOW": {Language.EN: "LOW", Language.ZH: "低"},
    "MEDIUM": {Language.EN: "MEDIUM", Language.ZH: "中"},
    "HIGH": {Language.EN: "HIGH", Language.ZH: "高"},
    # V3: Quant & regime
    "quant_header": {Language.EN: "Quantitative Analysis", Language.ZH: "量化分析"},
    "regime_header": {Language.EN: "Market Regime", Language.ZH: "市场状态"},
}


def t(key: str, lang: Language, **kwargs) -> str:
    """Get a translated template string, formatted with kwargs."""
    template = TEMPLATES.get(key, {}).get(lang, key)
    return template.format(**kwargs) if kwargs else template


def get_languages(config: dict) -> list[Language]:
    """Return list of languages to output based on config."""
    lang_str = config.get("language", "en")
    if lang_str == "both":
        return [Language.EN, Language.ZH]
    return [Language(lang_str)]
