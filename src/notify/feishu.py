import base64
import hashlib
import hmac
import logging
import os
import time

import httpx

from ..data.models import FinalRecommendation, ScannerResult, Signal
from ..i18n import Language, get_languages, t

logger = logging.getLogger(__name__)

SIGNAL_COLORS = {
    Signal.STRONG_BUY: "green",
    Signal.BUY: "turquoise",
    Signal.HOLD: "yellow",
    Signal.SELL: "orange",
    Signal.STRONG_SELL: "red",
}

SIGNAL_EMOJI = {
    Signal.STRONG_BUY: "🟢🟢",
    Signal.BUY: "🟢",
    Signal.HOLD: "🟡",
    Signal.SELL: "🔴",
    Signal.STRONG_SELL: "🔴🔴",
}


class FeishuNotifier:

    def __init__(self, config: dict | None = None, webhook_url: str | None = None, secret: str | None = None):
        self.config = config or {}
        self.languages = get_languages(self.config)
        self.webhook_url = webhook_url or os.getenv("FEISHU_WEBHOOK_URL", "")
        self.secret = secret or os.getenv("FEISHU_WEBHOOK_SECRET")
        self.client = httpx.Client(timeout=15.0)

        if not self.webhook_url:
            logger.warning("FEISHU_WEBHOOK_URL not set — notifications will be skipped")

    def _generate_sign(self) -> tuple[str, str]:
        timestamp = str(int(time.time()))
        string_to_sign = f"{timestamp}\n{self.secret}"
        hmac_code = hmac.new(
            string_to_sign.encode("utf-8"),
            digestmod=hashlib.sha256,
        ).digest()
        sign = base64.b64encode(hmac_code).decode("utf-8")
        return timestamp, sign

    def _post(self, payload: dict) -> bool:
        if not self.webhook_url:
            return False
        if self.secret:
            ts, sign = self._generate_sign()
            payload["timestamp"] = ts
            payload["sign"] = sign
        try:
            resp = self.client.post(self.webhook_url, json=payload)
            result = resp.json()
            ok = result.get("code") == 0 or result.get("StatusCode") == 0
            if not ok:
                logger.error(f"Feishu API error: {result}")
            return ok
        except Exception as e:
            logger.error(f"Feishu request failed: {e}")
            return False

    def build_card(self, rec: FinalRecommendation) -> dict:
        color = SIGNAL_COLORS.get(rec.signal, "blue")
        emoji = SIGNAL_EMOJI.get(rec.signal, "")
        risk = rec.risk_assessment
        lang0 = self.languages[0]
        is_zh = lang0 == Language.ZH

        elements: list[dict] = []

        # ── 1. Hero section: Price + Signal + Target + Quant Score ──
        target_str = f"  →  **${rec.price_target:.2f}**" if rec.price_target else ""
        upside = ""
        if rec.price_target and rec.current_price:
            pct = (rec.price_target - rec.current_price) / rec.current_price * 100
            upside = f"  ({pct:+.1f}%)"

        conf_label = "置信度" if is_zh else "Confidence"
        risk_label = "风险" if is_zh else "Risk"
        quant_label = "量化评分" if is_zh else "Quant Score"
        hero = (
            f"**{rec.company_name}**\n"
            f"💰 ${rec.current_price:.2f}{target_str}{upside}\n"
            f"📊 {conf_label}: **{rec.confidence:.0%}**  |  ⚠️ {risk_label}: **{risk.risk_level}**"
        )
        if rec.quant_score is not None:
            hero += f"  |  🔢 {quant_label}: **{rec.quant_score:.0f}/100**"
        elements.append({"tag": "markdown", "content": hero})

        # Market regime context
        if rec.market_regime:
            # Extract just the first line (regime + score)
            regime_first_line = rec.market_regime.split("\n")[0]
            regime_icon = "📈" if "BULL" in regime_first_line else "📉" if "BEAR" in regime_first_line else "↔️"
            elements.append({"tag": "markdown", "content": f"{regime_icon} {regime_first_line}"})

        # Earnings warning — prominent
        if rec.earnings_warning:
            elements.append({"tag": "markdown", "content": f"⏰ **{rec.earnings_warning}**"})

        elements.append({"tag": "hr"})

        # ── 2. Beginner Advice ──
        for lang in self.languages:
            advice_text = rec.beginner_advice or ""
            if advice_text:
                elements.append({
                    "tag": "markdown",
                    "content": f"**💡 {t('advice_header', lang)}**\n{advice_text}",
                })
            if lang == Language.EN and len(self.languages) > 1 and advice_text:
                elements.append({"tag": "hr"})

        if rec.beginner_advice:
            elements.append({"tag": "hr"})

        # ── 3. Risk Parameters with portfolio impact math ──
        max_loss_pct = risk.max_position_pct * risk.stop_loss_pct / 100
        example_portfolio = 10000
        position_amt = example_portfolio * risk.max_position_pct / 100
        max_loss_amt = position_amt * risk.stop_loss_pct / 100

        if is_zh:
            risk_line = (
                f"**📐 仓位管理**\n"
                f"最大仓位: **{risk.max_position_pct:.0f}%**（${position_amt:,.0f} / ${example_portfolio:,}组合）\n"
                f"止损位: **{risk.stop_loss_pct:.1f}%** → 最大亏损 **${max_loss_amt:,.0f}**（组合的{max_loss_pct:.2f}%）\n"
                f"风险收益比: **{risk.risk_reward_ratio:.1f}:1**"
            )
        else:
            risk_line = (
                f"**📐 Position Sizing**\n"
                f"Max Position: **{risk.max_position_pct:.0f}%** (${position_amt:,.0f} on ${example_portfolio:,} portfolio)\n"
                f"Stop-Loss: **{risk.stop_loss_pct:.1f}%** → Max Loss **${max_loss_amt:,.0f}** ({max_loss_pct:.2f}% of portfolio)\n"
                f"Risk/Reward: **{risk.risk_reward_ratio:.1f}:1**"
            )
        elements.append({"tag": "markdown", "content": risk_line})

        # ── 3b. Quantitative Score Breakdown ──
        if rec.quant_summary:
            elements.append({"tag": "hr"})
            quant_header = "🔢 量化分析" if is_zh else "🔢 Quantitative Analysis"
            elements.append({"tag": "markdown", "content": f"**{quant_header}**\n{rec.quant_summary}"})

        elements.append({"tag": "hr"})

        # ── 4. Analysis Summary ──
        for lang in self.languages:
            if lang == Language.ZH and len(self.languages) > 1:
                elements.append({"tag": "hr"})

            analysis = (
                f"**{t('analysis_header', lang)}**\n\n"
                f"📊 **{t('technical_header', lang)}:** {rec.technical_summary}\n\n"
                f"📈 **{t('fundamental_header', lang)}:** {rec.fundamental_summary}\n\n"
                f"💬 **{t('sentiment_header', lang)}:** {rec.sentiment_summary}"
            )
            elements.append({"tag": "markdown", "content": analysis})

        # ── 5. Philosophy Agents (if available) ──
        if rec.philosophy_summary:
            elements.append({"tag": "hr"})
            phil_header = "🧠 投资大师观点" if is_zh else "🧠 Investor Philosophy Perspectives"
            elements.append({
                "tag": "markdown",
                "content": f"**{phil_header}**\n{rec.philosophy_summary}",
            })

        # ── 5b. Bull/Bear Debate (if available, legacy) ──
        if rec.debate_summary:
            elements.append({"tag": "hr"})
            elements.append({
                "tag": "markdown",
                "content": f"**⚔️ {t('debate_header', lang0)}**\n{rec.debate_summary}",
            })

        # ── 6. Sector (if available) ──
        if rec.sector_summary:
            elements.append({
                "tag": "markdown",
                "content": f"**🏢 {t('sector_header', lang0)}**\n{rec.sector_summary}",
            })

        elements.append({"tag": "hr"})

        # ── 7. Key Risks + Catalysts ──
        risks_str = "\n".join(f"  • {r}" for r in risk.key_risks[:4])
        catalysts_str = "\n".join(f"  • {c}" for c in rec.catalysts[:4])
        risk_title = "⚠️ 主要风险" if is_zh else "⚠️ Key Risks"
        watchpoints = (
            f"**{risk_title}**\n{risks_str}\n\n"
            f"**🎯 {t('catalysts_header', lang0)}**\n{catalysts_str}"
        )
        elements.append({"tag": "markdown", "content": watchpoints})

        # ── 8. Footer with disclaimer ──
        disclaimers = " | ".join(t("disclaimer", lang) for lang in self.languages)
        footer = f"---\n_{rec.generated_at.strftime('%Y-%m-%d %H:%M')}_  |  _{disclaimers}_"
        elements.append({"tag": "markdown", "content": footer})

        # Title
        signal_text = t(rec.signal.value, lang0)
        title = f"{emoji} {rec.symbol} — {signal_text} ({rec.confidence:.0%})"

        return {
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": color,
            },
            "elements": elements,
        }

    def send(self, rec: FinalRecommendation) -> bool:
        card = self.build_card(rec)
        ok = self._post({"msg_type": "interactive", "card": card})
        if ok:
            logger.info(f"Feishu notification sent for {rec.symbol}")
        return ok

    def send_batch(self, recommendations: list[FinalRecommendation], delay: float = 0.3):
        success = 0
        for rec in recommendations:
            if self.send(rec):
                success += 1
            if delay > 0:
                time.sleep(delay)
        logger.info(f"Sent {success}/{len(recommendations)} Feishu notifications")

    def send_summary(self, recommendations: list[FinalRecommendation]) -> bool:
        if not recommendations:
            return False

        lang0 = self.languages[0]
        lines = [f"**📋 {t('summary_title', lang0)}**\n"]

        for rec in recommendations:
            emoji = SIGNAL_EMOJI.get(rec.signal, "")
            signal_text = t(rec.signal.value, lang0)
            target_str = f" → ${rec.price_target:.2f}" if rec.price_target else ""
            earn = f" ⏰" if rec.earnings_warning else ""
            quant = f" Q:{rec.quant_score:.0f}" if rec.quant_score is not None else ""
            lines.append(
                f"{emoji} **{rec.symbol}** ${rec.current_price:.2f}{target_str} "
                f"| {signal_text} ({rec.confidence:.0%}) "
                f"| Risk: {rec.risk_assessment.risk_level}{quant}{earn}"
            )

        disclaimers = " | ".join(t("disclaimer", lang) for lang in self.languages)
        lines.append(f"\n---\n_{disclaimers}_")

        card = {
            "header": {
                "title": {"tag": "plain_text", "content": f"🏦 {t('summary_title', lang0)}"},
                "template": "blue",
            },
            "elements": [{"tag": "markdown", "content": "\n".join(lines)}],
        }
        ok = self._post({"msg_type": "interactive", "card": card})
        if ok:
            logger.info("Feishu summary notification sent")
        return ok

    def send_scanner_results(self, results: list[ScannerResult]) -> bool:
        if not results:
            return False

        lang0 = self.languages[0]
        lines = [f"**🔍 {t('scanner_title', lang0)}**\n"]

        for r in results:
            tags = " ".join(f"`{tag}`" for tag in r.filter_tags)
            rsi_str = f" RSI:{r.rsi_14:.0f}" if r.rsi_14 else ""
            score_str = f" 🎯{r.scan_score:.0f}pt" if r.scan_score else ""
            lines.append(
                f"**{r.symbol}** ${r.current_price:.2f} ({r.change_pct:+.1f}%) "
                f"Vol:{r.volume_ratio:.1f}x{rsi_str}{score_str} {tags}"
            )

        card = {
            "header": {
                "title": {"tag": "plain_text", "content": f"🔍 {t('scanner_title', lang0)}"},
                "template": "purple",
            },
            "elements": [{"tag": "markdown", "content": "\n".join(lines)}],
        }
        ok = self._post({"msg_type": "interactive", "card": card})
        if ok:
            logger.info("Feishu scanner results sent")
        return ok
