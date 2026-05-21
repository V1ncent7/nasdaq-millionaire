"""Feishu card builder — 3-section Chinese layout.

Sections:
  1. 关键结论 (Key Takeaways)  — regime, counts, conflict warnings
  2. 持仓个股分析 (Position Analysis) — action-required first, then hold
  3. 需要新购的个股分析 (Buy Candidates) — top-N with LLM depth

Display modes:
  "retail"    — zero-finance-background user. Plain-language regime copy,
                star-rated candidates, no ticker backticks, no "LLM X" tags,
                no "SPY 52W high / size multiplier" jargon. This is what the
                friend-using-the-bot sees on Feishu.
  "developer" — the original engineering view. Keeps the SPY statistics,
                raw factor scores, LLM signal labels, and conflict taxonomy
                so the operator can audit pipeline decisions. Not the
                default — must be explicitly requested by the caller.

Input is assembled by the cron script:
  - DailySignal (quant verdicts)
  - dict[symbol, FinalRecommendation] (LLM analyses)
  - list[BuyCandidate] + their LLM analyses
  - dict[symbol, ConflictAssessment]
"""
from __future__ import annotations

from typing import Literal, Optional

from scripts.action_plan import ExecutionPlan
from scripts.daily_portfolio_signal import DailySignal, PositionAction
from scripts.market_scanner import BuyCandidate
from scripts.quant_llm_conflict import ConflictAssessment
from src.data.models import FinalRecommendation
from src.framework.strategist_advice_validator import extract_stop_loss_phrase


DisplayMode = Literal["retail", "developer"]


ACTION_ZH = {
    "STOP_LOSS": "止损", "TAKE_PROFIT": "止盈",
    "ADD": "加仓", "HOLD": "保持",
}
# Retail action copy — full phrase instead of a single verb. HOLD in retail
# mode is never surfaced in the actionable bucket unless there's a conflict,
# so we say "先留意" instead of the passive "保持".
ACTION_ZH_RETAIL = {
    "STOP_LOSS": "卖出（止损）", "TAKE_PROFIT": "卖出（获利了结）",
    "ADD": "买入（加仓）", "HOLD": "先留意",
}
ACTION_EMOJI = {
    "STOP_LOSS": "🔴", "TAKE_PROFIT": "🟠",
    "ADD": "🔵", "HOLD": "🟢",
}
REGIME_EMOJI = {
    "NORMAL": "🟢", "CAUTION": "🟡",
    "DEFENSIVE": "🟠", "CRISIS": "🔴",
}
REGIME_ZH_RETAIL = {
    "NORMAL": "平稳运行 —— 可以按平常节奏操作，不用紧张",
    "CAUTION": "略有风险 —— 谨慎一些，新买尽量少做",
    "DEFENSIVE": "需要谨慎 —— 暂时不要新买，守住已有仓位",
    "CRISIS": "严重风险 —— 先别动任何股票，观察几天",
}
CONFLICT_EMOJI = {
    "none": "", "minor": "⚠️ ", "major": "🚨 ",
}
ACTION_ORDER = {"STOP_LOSS": 0, "TAKE_PROFIT": 1, "ADD": 2, "HOLD": 3}


# ── Retail-mode helpers ─────────────────────────────────────────────────────

def _score_to_stars_retail(score: float) -> str:
    """Factor score → ⭐ rating + plain-language **scanner strength**.

    NOTE: These stars describe the QUANT SCANNER's score — "how attractive do
    the price factors look?" — NOT "should I buy this today?". The LLM
    strategist's action_advice (NEW_BUY / WAIT / etc.) is what actually tells
    the user whether to act. Therefore the label must NOT use recommendation
    language ("推荐度极高") — otherwise a 5-star stock with a WAIT verdict
    reads as self-contradictory.

    Bands chosen to match the add-gate thresholds in daily_portfolio_signal:
      ≥ 90 : very strong signals across every factor
      80-89: clear alignment, typical "good candidate"
      70-79: borderline — still passes scanner but softer
      < 70 : sub-threshold (rarely reaches this section but handled anyway)
    """
    if score >= 90:
        return "⭐⭐⭐⭐⭐ 综合评分很强"
    if score >= 80:
        return "⭐⭐⭐⭐ 综合评分较强"
    if score >= 70:
        return "⭐⭐⭐ 综合评分中等"
    return "⭐⭐ 综合评分偏弱"


# Retail candidate header — emoji + label driven by the LLM strategist's
# final action_advice (NOT the scanner score), so the visual hierarchy always
# matches the "should I buy this today" answer below.
CANDIDATE_ACTION_RETAIL = {
    "NEW_BUY": ("✅", "可以买入"),
    "ADD":     ("✅", "可以加仓"),
    "WAIT":    ("⏳", "等合适价格再买"),
    "HOLD":    ("🟢", "值得关注"),
    "TRIM":    ("🟠", "暂不建议买入"),
    "EXIT":    ("🔴", "暂不建议买入"),
}


def _candidate_retail_header(
    action_advice: Optional[str],
) -> tuple[str, str]:
    """Return (emoji, label) for a candidate row based on LLM action_advice.

    When there is no LLM verdict yet, default to "值得关注" — the scanner
    flagged it, but we don't make an explicit buy/wait call.
    """
    if action_advice and action_advice in CANDIDATE_ACTION_RETAIL:
        return CANDIDATE_ACTION_RETAIL[action_advice]
    return ("🔵", "值得关注")


def _factor_to_plain_retail(factor) -> str:
    """Turn momentum + trend numeric scores into two plain-language phrases.

    Keeps the retail reader aware of WHY the candidate scored high without
    leaking "动量 100 · 趋势 85" as raw numbers.
    """
    bits = []
    m = factor.momentum_3m
    if m >= 80:
        bits.append("近期价格走势很强")
    elif m >= 60:
        bits.append("近期价格走势稳定")
    else:
        bits.append("近期价格走势偏弱")

    t = factor.trend_200d
    if t >= 80:
        bits.append("长期方向向上")
    elif t >= 60:
        bits.append("长期方向平稳")
    else:
        bits.append("长期方向向下")

    return "，".join(bits)


def _retail_conflict_hint(conflict_level: str, final_action: str) -> str:
    """Retail copy for the XLE-style conflict footer.

    Avoids all internal vocabulary ("底层算法", "策略师", "共识明朗", "分歧").
    Focuses on what the user should DO, not on our internal mechanism.
    """
    if conflict_level == "major":
        return (
            "📢 这只股票今天情况比较复杂 —— 为了稳妥，我们先不做操作，"
            "再多看几天。你什么都不用管。"
        )
    # minor
    return (
        "📢 这只股票有一点需要留意，但今天不用动。继续观察，"
        "等情况明朗了再说。"
    )


def _fmt_pct(x: Optional[float], digits: int = 2) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:+.{digits}f}%"


def _fmt_price_target(rec: FinalRecommendation) -> str:
    """Return either `$low - $high` range or a single `$target` point."""
    if rec.price_target_low and rec.price_target_high:
        return f"${rec.price_target_low:.2f} – ${rec.price_target_high:.2f}"
    if rec.price_target:
        return f"${rec.price_target:.2f}"
    return "n/a"


def _truncate(text: str, limit: int = 220) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# Per-dimension truncation cap. Mobile-readable but preserves substance —
# typically captures the first sentence of each agent's summary.
_REASON_LINE_LIMIT: int = 140


def _compact_reason_lines(rec: Optional[FinalRecommendation]) -> list[str]:
    """Return up-to-3 markdown quote-lines digesting the LLM's per-dimension
    reasoning (technical / fundamental / sentiment) for a stock.

    Each summary is truncated to ~140 chars and prefixed with a dimension
    emoji so the user reads "why" before the strategist's "what to do":

        > 📈 **技术面:** RSI 75 接近超买…
        > 💰 **基本面:** ETF 跟踪原油，无传统估值…
        > 💬 **情绪面:** F&G 66 偏贪婪，VIX 18.7 低波动…

    Returns an empty list when `rec` is None or all three summaries are
    empty (degraded LLM run) — the caller emits no analysis block in that
    case rather than a row of empty placeholders.
    """
    if rec is None:
        return []
    lines: list[str] = []
    pairs = (
        ("📈", "技术面", rec.technical_summary),
        ("💰", "基本面", rec.fundamental_summary),
        ("💬", "情绪面", rec.sentiment_summary),
    )
    for emoji, label, text in pairs:
        if text and text.strip():
            lines.append(
                f"> {emoji} **{label}:** {_truncate(text, _REASON_LINE_LIMIT)}"
            )
    return lines


# ── Section 1 ────────────────────────────────────────────────────────────────


def build_section_1_summary(
    signal: DailySignal,
    conflicts: dict[str, ConflictAssessment],
    display_mode: DisplayMode = "retail",
) -> str:
    """关键结论 — regime + counts + conflict warnings.

    Retail mode drops SPY-ticker statistics, "仓位倍率", and the "量化-LLM
    裁决" taxonomy. Counts are expressed as plain-language action totals
    ("需要操作 X 只，继续持有 Y 只") rather than 4-emoji breakdowns.

    Developer mode keeps the full engineering view — SPY stats, size
    multiplier, 4-emoji action breakdown, and the conflict taxonomy —
    so an operator can still audit pipeline decisions.
    """
    regime = signal.regime
    regime_emoji = REGIME_EMOJI.get(regime.regime, "")

    # Conflict tallies — shared by both modes, rendered differently below.
    major_conflicts = [s for s, c in conflicts.items() if c.conflict_level == "major"]
    minor_conflicts = [s for s, c in conflicts.items() if c.conflict_level == "minor"]

    if display_mode == "developer":
        lines = [
            f"**{regime_emoji} 大盘机制:** {regime.regime}  ·  仓位倍率 × {regime.size_multiplier:.2f}",
            (
                f"SPY ${regime.spy_price:,.2f}  ·  52W 高 ${regime.spy_52w_high:,.2f}"
                f"  ·  距高点 {regime.spy_dd * 100:+.2f}%"
            ),
            "",
            f"**今日摘要:** {signal.n_positions} 只持仓  ·  "
            f"🔴 止损 {signal.n_stop_loss}  ·  🟠 止盈 {signal.n_take_profit}  ·  "
            f"🔵 加仓 {signal.n_add}  ·  🟢 保持 {signal.n_hold}",
        ]
        if major_conflicts or minor_conflicts:
            lines.append("")
            parts = []
            if major_conflicts:
                parts.append(f"🚨 重大冲突 {len(major_conflicts)}: {', '.join(major_conflicts)}")
            if minor_conflicts:
                parts.append(f"⚠️ 轻度分歧 {len(minor_conflicts)}: {', '.join(minor_conflicts)}")
            lines.append("**量化-LLM 裁决:** " + " · ".join(parts))
        lines.append("")
        lines.append(regime.advice)
        return "\n".join(lines)

    # ── retail mode ─────────────────────────────────────────────────────
    regime_desc = REGIME_ZH_RETAIL.get(regime.regime, regime.regime)
    n_actionable = (
        signal.n_stop_loss + signal.n_take_profit + signal.n_add
        + len(set(major_conflicts) | set(minor_conflicts))
    )
    # Clip against total positions in case conflict symbols also appear as
    # actionable (to avoid double-counting in the quick tally).
    n_actionable = min(n_actionable, signal.n_positions)
    n_hold_only = signal.n_positions - n_actionable

    lines = [
        f"**{regime_emoji} 今日市场状态:** {regime_desc}",
        "",
        f"**📊 今日提示:** 你有 **{signal.n_positions}** 只股票，"
        f"今天需要操作 **{n_actionable}** 只，其余 **{n_hold_only}** 只继续持有。",
    ]

    # Tell the user the actionable count already includes any conflict-
    # flagged positions — they're still listed below for transparency but
    # the system has made a decision, so the user doesn't need to resolve
    # the "disagreement" themselves.
    n_conflicts = len(major_conflicts) + len(minor_conflicts)
    if n_conflicts > 0:
        lines.append(
            f"\n其中 **{n_conflicts}** 只情况稍复杂，系统已替你做了稳妥决定，"
            "详情见下方说明。"
        )

    return "\n".join(lines)


# ── Section 2 ────────────────────────────────────────────────────────────────


def _format_execution_block(plan: ExecutionPlan) -> list[str]:
    """Render an ExecutionPlan as 【执行】【入场】【止损】【目标】 lines.

    Every actionable position shows concrete numbers (shares, $, price levels)
    so the operator can paste into a broker without derivation.
    """
    lines: list[str] = []
    if plan.shares_delta != 0 and plan.notes:
        # Use the first note as the headline (shares + $ + sizing math)
        lines.append(f"> 【执行】 {plan.notes[0]}")
    elif plan.notes:
        lines.append(f"> 【执行】 {plan.notes[0]}")

    if plan.entry_zones:
        zone_parts = []
        for price, frac in plan.entry_zones:
            pct = f"{frac * 100:.0f}%"
            zone_parts.append(f"${price:.2f} ({pct})")
        lines.append(f"> 【入场】 分 {len(plan.entry_zones)} 批: " + " · ".join(zone_parts))

    if plan.stop_loss_price is not None:
        pct_str = f" (−{plan.stop_loss_pct * 100:.1f}%)" if plan.stop_loss_pct else ""
        lines.append(f"> 【止损】 ${plan.stop_loss_price:.2f}{pct_str}")

    target_bits = []
    if plan.price_target_low and plan.price_target_high:
        target_bits.append(f"区间 ${plan.price_target_low:.2f} – ${plan.price_target_high:.2f}")
    elif plan.price_target_mid:
        target_bits.append(f"${plan.price_target_mid:.2f}")
    if plan.take_profit_ladder:
        ladder_parts = []
        for price, frac in plan.take_profit_ladder:
            ladder_parts.append(f"${price:.2f} 卖 {frac * 100:.0f}%")
        if ladder_parts:
            target_bits.append(" · ".join(ladder_parts))
    if target_bits:
        lines.append("> 【目标】 " + "  |  ".join(target_bits))

    # If there are additional notes beyond the headline, surface them too
    for extra_note in plan.notes[1:]:
        lines.append(f"> {extra_note}")
    return lines


def _build_position_row(
    a: PositionAction,
    llm_rec: Optional[FinalRecommendation],
    conflict: Optional[ConflictAssessment],
    plan: Optional[ExecutionPlan] = None,
    display_mode: DisplayMode = "retail",
) -> list[str]:
    """Return the markdown lines for a single actionable position."""
    dd = _fmt_pct(a.cost_dd if a.cost_dd is not None else a.peak_dd)
    final_action = conflict.final_action if conflict else a.action
    # Emoji follows the RESOLVED action, not the quant-originating action. Otherwise
    # a vetoed ADD would render as "🔵 USO 保持" (blue-ADD emoji + HOLD label),
    # which confuses the retail reader.
    emoji = ACTION_EMOJI.get(final_action, "")

    if display_mode == "retail":
        # Retail: drop backticks, drop ⚠️/🚨 (covered by the explanation below),
        # use full-phrase action verbs instead of bare "止损/止盈/加仓/保持".
        action_label = ACTION_ZH_RETAIL.get(final_action, final_action)
        header = (
            f"{emoji} **{a.symbol}** —— {action_label}  "
            f"（持仓盈亏 {dd}，现价 ${a.current_price}）"
        )
    else:
        conflict_tag = CONFLICT_EMOJI.get(conflict.conflict_level if conflict else "none", "")
        header = (
            f"{emoji} `{a.symbol}` **{ACTION_ZH.get(final_action, final_action)}**  "
            f"({dd},  现价 ${a.current_price})  {conflict_tag}"
        )
        # TAKE_PROFIT + LLM bullish still uses a scale_factor=0.5 half-trim —
        # surface this one legitimate half-size case to the operator.
        if conflict and conflict.scale_factor < 1.0 and conflict.scale_factor > 0.0:
            header += f"  · 只执行 {conflict.scale_factor:.0%}"

    rows = [header]

    # Concrete execution block FIRST — shares / entry / stop / target
    if plan is not None and plan.action_type not in ("HOLD",):
        rows.extend(_format_execution_block(plan))

    # Round 7: surface the WHY before the WHAT. Each dimension (technical /
    # fundamental / sentiment) gets one truncated line so the user reads the
    # rationale before the strategist's conclusion. Empty summaries render
    # nothing — never a placeholder row.
    rows.extend(_compact_reason_lines(llm_rec))

    # Strategist's plain-language conclusion (the "what to do") follows.
    if llm_rec is not None and llm_rec.beginner_advice:
        rows.append(f"> 💬 **策略师建议:** {_truncate(llm_rec.beginner_advice, 280)}")

    # Quant-LLM divergence rendering splits by mode.
    if conflict and conflict.conflict_level != "none":
        if display_mode == "retail":
            # Prefer the LLM's own `divergence_note` (plain-language, no jargon);
            # fall back to a user-oriented action hint rather than "底层算法 vs
            # 策略师" internal vocabulary.
            if llm_rec is not None and llm_rec.divergence_note:
                rows.append(
                    f"> 💡 **温馨提示:** {_truncate(llm_rec.divergence_note, 280)}"
                )
            else:
                rows.append(
                    "> "
                    + _retail_conflict_hint(conflict.conflict_level, final_action)
                )
        else:
            # Developer: surface the internal mechanism so ops can audit it.
            divergence_text: Optional[str] = None
            if llm_rec is not None and llm_rec.divergence_note:
                divergence_text = llm_rec.divergence_note
            elif conflict.conflict_level == "major":
                divergence_text = (
                    "我们的底层算法和策略师判断不一致 — 为了安全起见,本次采取更谨慎的方向。"
                )
            elif conflict.conflict_level == "minor":
                divergence_text = (
                    "我们的底层算法和策略师有轻度分歧,本次以策略师判断为准 —— "
                    "等两边共识明朗后再行动。"
                )
            if divergence_text:
                rows.append(f"> 💡 **机器异动预警:** {_truncate(divergence_text, 280)}")

    return rows


def build_section_2_positions(
    signal: DailySignal,
    llm_by_symbol: dict[str, FinalRecommendation],
    conflicts: dict[str, ConflictAssessment],
    execution_plans: Optional[dict[str, ExecutionPlan]] = None,
    display_mode: DisplayMode = "retail",
) -> str:
    """持仓个股分析 — actionable first, then summary of held positions."""
    execution_plans = execution_plans or {}
    actions = list(signal.actions)
    actions.sort(key=lambda x: (
        ACTION_ORDER.get(
            conflicts[x.symbol].final_action if x.symbol in conflicts else x.action,
            999,
        ),
        -(x.cost_dd or 0),
    ))

    # Split: actionable vs pure-hold.
    # A position is "actionable" (gets the full retail-UX row) if EITHER:
    #   - its final_action is not HOLD, OR
    #   - a quant-LLM conflict was raised (user needs to see the explanation
    #     even if the resolved action is HOLD — otherwise a vetoed ADD hides
    #     in the compact held bucket with only a ⚠️ emoji).
    def _final(a: PositionAction) -> str:
        return conflicts[a.symbol].final_action if a.symbol in conflicts else a.action

    def _has_conflict(a: PositionAction) -> bool:
        c = conflicts.get(a.symbol)
        return c is not None and c.conflict_level != "none"

    actionable = [a for a in actions if _final(a) != "HOLD" or _has_conflict(a)]
    held = [a for a in actions if _final(a) == "HOLD" and not _has_conflict(a)]

    header_title = (
        "**📊 你的股票今日情况**" if display_mode == "retail"
        else "**📊 持仓个股分析**"
    )
    actionable_label = (
        "**需要留意或操作的股票:**" if display_mode == "retail"
        else "**需要变动的持仓:**"
    )
    empty_copy = (
        "_今天没有需要操作的股票 —— 下面的都继续持有即可。_"
        if display_mode == "retail"
        else "_本日无需调整的持仓动作。_"
    )
    held_label = (
        "**继续持有（今天什么都不用做）:**" if display_mode == "retail"
        else "**保持持有:**"
    )

    lines: list[str] = [header_title, ""]
    if actionable:
        lines.append(actionable_label)
        for a in actionable:
            lines.extend(_build_position_row(
                a, llm_by_symbol.get(a.symbol), conflicts.get(a.symbol),
                execution_plans.get(a.symbol),
                display_mode=display_mode,
            ))
            lines.append("")  # blank line between rows
    else:
        lines.append(empty_copy)
        lines.append("")

    if held:
        held_parts: list[str] = []
        for a in held:
            if display_mode == "retail":
                # Plain ticker + PnL only — no backticks, no "LLM HOLD" label
                # (LLM is internal jargon; signal value is internal vocabulary).
                held_parts.append(f"{a.symbol} ({_fmt_pct(a.cost_dd, 1)})")
            else:
                llm = llm_by_symbol.get(a.symbol)
                llm_flag = ""
                conflict = conflicts.get(a.symbol)
                if conflict and conflict.conflict_level != "none":
                    llm_flag = f" {CONFLICT_EMOJI[conflict.conflict_level]}"
                if llm is not None:
                    held_parts.append(
                        f"`{a.symbol}` ({_fmt_pct(a.cost_dd, 1)}, LLM {llm.signal.value}){llm_flag}"
                    )
                else:
                    held_parts.append(f"`{a.symbol}` ({_fmt_pct(a.cost_dd, 1)})")
        lines.append(f"{held_label} " + "  ·  ".join(held_parts))

    return "\n".join(lines)


# ── Section 3 ────────────────────────────────────────────────────────────────


def build_section_3_candidates(
    candidates: list[BuyCandidate],
    llm_by_symbol: dict[str, FinalRecommendation],
    top_n: int = 3,
    execution_plans: Optional[dict[str, ExecutionPlan]] = None,
    display_mode: DisplayMode = "retail",
) -> str:
    """需要新购的个股分析 — top-N candidates with LLM depth + concrete plan.

    Retail mode replaces the raw "因子评分 94 (动量 100 · 趋势 85)" with a
    ⭐-rating + plain-language characterisation ("近期价格走势很强，长期
    方向向上"). Developer mode preserves the raw numbers for audit.
    """
    if not candidates:
        empty_msg = (
            "_今天没有值得特别关注的新股票。_" if display_mode == "retail"
            else "_本日无满足因子门槛的新购候选。_"
        )
        header = (
            "**🛒 今日值得关注的新股票**" if display_mode == "retail"
            else "**🛒 新购候选分析**"
        )
        return f"{header}\n\n{empty_msg}"

    execution_plans = execution_plans or {}
    chosen = candidates[:top_n]

    if display_mode == "retail":
        lines: list[str] = [
            f"**🛒 今日值得关注的新股票** (精选 {len(chosen)} 只)",
            "",
        ]
    else:
        lines = [
            f"**🛒 新购候选分析** (top {len(chosen)} / 扫描池 {len(candidates)} 只达标)",
            "",
        ]

    for c in chosen:
        if display_mode == "retail":
            stars = _score_to_stars_retail(c.score)
            traits = _factor_to_plain_retail(c.factor)
            overlap = (
                f"  （提示：和你已有的 {', '.join(c.overlap_with)} 风格接近）"
                if c.overlap_with else ""
            )
            # Header emoji + label follows the LLM strategist's final verdict,
            # NOT the scanner score. A 5-star stock the LLM says WAIT on must
            # visually lead with ⏳ "等合适价格再买" — otherwise the stars
            # read as "buy now" and contradict the advice line below.
            rec_for_header = llm_by_symbol.get(c.symbol)
            action_advice = rec_for_header.action_advice if rec_for_header else None
            emoji, label = _candidate_retail_header(action_advice)
            lines.append(
                f"{emoji} **{c.symbol}** —— {label}  ·  现价 ${c.current_price:.2f}"
            )
            lines.append(f"> {traits}  （{stars}）{overlap}")
        else:
            overlap = f" ⚠️ 与 {','.join(c.overlap_with)} 敞口重叠" if c.overlap_with else ""
            lines.append(
                f"🔵 `{c.symbol}` 因子评分 **{c.score:.0f}** "
                f"(动量 {c.factor.momentum_3m:.0f} · 趋势 {c.factor.trend_200d:.0f}) "
                f"· 现价 ${c.current_price:.2f}{overlap}"
            )

        plan = execution_plans.get(c.symbol)
        if plan is not None and plan.action_type in ("NEW_BUY", "ADD"):
            lines.extend(_format_execution_block(plan))

        rec = llm_by_symbol.get(c.symbol)
        if rec is not None:
            # Round 7: per-dimension reasoning surfaces BEFORE the strategist's
            # conclusion so the user reads the why before the what.
            lines.extend(_compact_reason_lines(rec))
            if rec.beginner_advice:
                lines.append(f"> 💬 **策略师建议:** {_truncate(rec.beginner_advice, 280)}")
                # Surface the stop-loss phrase on its own line so the operator
                # sees it without scanning the paragraph. Only applies to
                # retail mode; developer mode keeps the compact single-line form.
                if display_mode == "retail":
                    stop_phrase = extract_stop_loss_phrase(rec.beginner_advice)
                    if stop_phrase:
                        lines.append(f"> 🛑 **{stop_phrase}**")
            elif rec.action_advice:
                action_advice_zh = {
                    "NEW_BUY": "建议买入", "WAIT": "暂不买入,先观望",
                    "ADD": "建议加仓", "HOLD": "继续持有",
                    "TRIM": "建议减仓", "EXIT": "建议清仓",
                }.get(rec.action_advice, rec.action_advice)
                lines.append(f"> 💬 **策略师建议:** {action_advice_zh}")
            if rec.divergence_note:
                label = "温馨提示" if display_mode == "retail" else "机器异动预警"
                lines.append(f"> 💡 **{label}:** {_truncate(rec.divergence_note, 280)}")
        lines.append("")

    return "\n".join(lines).rstrip()


# ── Full card assembly ───────────────────────────────────────────────────────


def build_card(
    signal: DailySignal,
    llm_by_symbol: dict[str, FinalRecommendation],
    candidates: list[BuyCandidate],
    candidate_llm_by_symbol: dict[str, FinalRecommendation],
    conflicts: dict[str, ConflictAssessment],
    top_n_candidates: int = 3,
    position_plans: Optional[dict[str, ExecutionPlan]] = None,
    candidate_plans: Optional[dict[str, ExecutionPlan]] = None,
    display_mode: DisplayMode = "retail",
) -> dict:
    """Build the final Feishu interactive card payload.

    display_mode="retail" (default) produces the zero-finance-background
    user card that gets pushed to the friend's Feishu. "developer" keeps
    the original engineering view with SPY stats, 4-emoji counts, and the
    "量化-LLM 裁决" conflict taxonomy — for operator auditing only.
    """
    regime = signal.regime
    regime_emoji = REGIME_EMOJI.get(regime.regime, "")
    template = {"NORMAL": "green", "CAUTION": "yellow",
                "DEFENSIVE": "orange", "CRISIS": "red"}.get(regime.regime, "blue")

    section_1 = build_section_1_summary(signal, conflicts, display_mode=display_mode)
    section_2 = build_section_2_positions(
        signal, llm_by_symbol, conflicts, position_plans,
        display_mode=display_mode,
    )
    section_3 = build_section_3_candidates(
        candidates, candidate_llm_by_symbol, top_n_candidates, candidate_plans,
        display_mode=display_mode,
    )

    elements = [
        {"tag": "markdown", "content": section_1},
        {"tag": "hr"},
        {"tag": "markdown", "content": section_2},
        {"tag": "hr"},
        {"tag": "markdown", "content": section_3},
    ]

    title_content = (
        "📬 今日股票提示"
        if display_mode == "retail"
        else f"{regime_emoji} 每日组合信号 — {regime.regime}"
    )
    card = {
        "header": {
            "title": {"tag": "plain_text", "content": title_content},
            "template": template,
        },
        "elements": elements,
    }
    return card
