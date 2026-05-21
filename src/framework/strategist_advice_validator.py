"""Validator for 顶级评分标的 (five-star) `beginner_advice` output.

Enforces the 8 hard rules defined in
`roles/chief_strategist/prompts/zh_suffix.md` → Step 10.

The validator is used:
  1. As a regression gate in `tests/test_chief_strategist_prompt.py`.
  2. As a runtime sanity check in the pipeline (post-LLM), so a regressed
     prompt edit cannot silently ship broken advice.

Design:
  - `validate_fivestar_advice(advice, *, is_fivestar, current_price, ...)`
    returns a frozen tuple of violation strings. Empty tuple = clean.
  - No external deps. Pure regex + string checks.
  - The caller decides how to react (log warning, replace advice, escalate).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

# ── Rule 1: Banned fuzzy phrases ─────────────────────────────────────────────
# These are "non-advice" placeholders — they sound helpful but tell the
# retail user nothing actionable. Five-star picks must never use them.
BANNED_FUZZY_PHRASES: Final[tuple[str, ...]] = (
    "等合适价格",
    "等待时机",
    "择机买入",
    "酌情考虑",
    "适时介入",
    "择机进场",
    "合适时机",
)

# ── Rule 2 & 3: Allowed output shapes & required triad ───────────────────────
# Any non-"do not buy today" advice must expose concrete numbers for
# (a) entry or trigger, (b) stop-loss, (c) target or take-profit.
_STOP_LOSS_PATTERN = re.compile(r"跌破\s*\$?\s*[\d,]+(?:\.\d+)?\s*就卖")
_ENTRY_OR_TRIGGER_PATTERN = re.compile(
    r"(?:现价\s*\$?\s*[\d,]+(?:\.\d+)?\s*合适)"
    r"|(?:等到\s*\$?\s*[\d,]+(?:\.\d+)?\s*再(?:买|考虑))"
    r"|(?:低于\s*\$?\s*[\d,]+(?:\.\d+)?\s*再买)"
    r"|(?:建议立即买入)"
)
_TARGET_PATTERN = re.compile(
    r"(?:涨到\s*\$?\s*[\d,]+(?:\.\d+)?\s*(?:先卖|就卖|卖\s*\d+))"
    r"|(?:目标\s*\$?\s*[\d,]+(?:\.\d+)?)"
    r"|(?:目标仓位\s*[\d,]+\s*股)"
    r"|(?:12\s*个月目标)"
)

_TODAY_NOT_RECOMMENDED = re.compile(r"今日不建议买入|今天不建议买入")

# Rule 4: WAIT-class advice must include BOTH a trigger price AND a stop.
_WAIT_TRIGGER_PATTERN = re.compile(
    r"等到\s*\$?\s*[\d,]+(?:\.\d+)?\s*再(?:买|考虑)"
    r"|低于\s*\$?\s*[\d,]+(?:\.\d+)?\s*再买"
)

# Rule 5: Validity timebox for trigger-type advice.
_VALIDITY_PATTERN = re.compile(
    r"(?:仅今日有效)"
    r"|(?:仅当日有效)"
    r"|(?:连续\s*\d+\s*个?交易日未触发)"
    r"|(?:若\d+日内未触发)"
)

# Rule 8: Extreme-volatility warning required when daily range > 8%.
_VOLATILITY_NOTICE_PATTERN = re.compile(
    r"今日波动较大|波动剧烈|请分批谨慎操作|请谨慎执行"
)


@dataclass(frozen=True)
class FivestarContext:
    """Context needed to run all eight rules. All fields optional —
    validator skips rules whose inputs are missing."""

    current_price: float | None = None
    days_until_earnings: int | None = None
    vix_level: float | None = None
    today_range_pct: float | None = None  # e.g. 0.082 for 8.2%


def validate_fivestar_advice(
    advice: str,
    *,
    is_fivestar: bool,
    ctx: FivestarContext | None = None,
) -> tuple[str, ...]:
    """Return a tuple of human-readable violations. Empty = clean.

    ``advice`` is the raw `beginner_advice` text produced by the strategist.
    ``is_fivestar`` must be True for picks with ``factor_composite >= 90``.
    Non-fivestar advice is passed through untouched (empty tuple).
    """
    if not is_fivestar:
        return ()

    ctx = ctx or FivestarContext()
    violations: list[str] = []

    # Rule 1: banned phrases
    hit = [p for p in BANNED_FUZZY_PHRASES if p in advice]
    if hit:
        violations.append(
            f"rule1_fuzzy_phrase: advice contains banned phrase(s) {hit}"
        )

    # Short-circuit: "今日不建议买入" is a legal terminal form (rule 2).
    if _TODAY_NOT_RECOMMENDED.search(advice):
        # Rules 3/4/5 do not apply to the "don't buy" branch.
        # Still enforce rule 8 if extreme volatility context given.
        _check_volatility_rule(advice, ctx, violations)
        return tuple(violations)

    # Rule 6: volatility/earnings gate — top picks must NOT have a buy
    # advice when near earnings or in a fear regime.
    if ctx.days_until_earnings is not None and ctx.days_until_earnings <= 3:
        violations.append(
            f"rule6_earnings_blackout: days_until_earnings={ctx.days_until_earnings} "
            "— fivestar pick must output '今日不建议买入'"
        )
    if ctx.vix_level is not None and ctx.vix_level > 25:
        violations.append(
            f"rule6_vix_too_high: VIX={ctx.vix_level:.1f} > 25 — "
            "fivestar pick must output '今日不建议买入'"
        )

    # Rule 3: triad (entry, stop, target) must all appear
    has_entry = bool(_ENTRY_OR_TRIGGER_PATTERN.search(advice))
    has_stop = bool(_STOP_LOSS_PATTERN.search(advice))
    has_target = bool(_TARGET_PATTERN.search(advice))
    if not has_entry:
        violations.append("rule3_missing_entry: no entry/trigger price detected")
    if not has_stop:
        violations.append(
            "rule3_missing_stop: no stop-loss (跌破 $XXX 就卖) detected"
        )
    if not has_target:
        violations.append("rule3_missing_target: no target/take-profit detected")

    # Rule 4: WAIT-class advice must have both a trigger price AND a stop.
    if _WAIT_TRIGGER_PATTERN.search(advice) and not has_stop:
        violations.append("rule4_wait_missing_stop_after_trigger")

    # Rule 5: trigger advice must include a validity clause
    if _WAIT_TRIGGER_PATTERN.search(advice) and not _VALIDITY_PATTERN.search(advice):
        violations.append(
            "rule5_trigger_missing_validity: missing '仅今日有效' or "
            "'连续 N 个交易日未触发' clause"
        )

    # Rule 7: entry price must be within [current × 0.97, current × 1.01]
    if ctx.current_price is not None:
        _check_entry_range_rule(advice, ctx.current_price, violations)

    # Rule 8: extreme volatility notice
    _check_volatility_rule(advice, ctx, violations)

    return tuple(violations)


def _check_volatility_rule(
    advice: str, ctx: FivestarContext, violations: list[str]
) -> None:
    if ctx.today_range_pct is not None and ctx.today_range_pct > 0.08:
        if not _VOLATILITY_NOTICE_PATTERN.search(advice):
            violations.append(
                f"rule8_volatility_notice_missing: today_range_pct="
                f"{ctx.today_range_pct:.1%} (>8%) requires extreme-volatility notice"
            )


_NUMBER_PATTERN = re.compile(r"\$?\s*(\d{1,6}(?:\.\d{1,4})?)")


def _check_entry_range_rule(
    advice: str, current_price: float, violations: list[str]
) -> None:
    """Rule 7: every explicit entry/trigger price must sit inside
    [current × 0.97, current × 1.01]. Other numbers (股/$/stop/target)
    are ignored — only numbers adjacent to 现价/等到/低于 keywords count.
    """
    lo = current_price * 0.97
    hi = current_price * 1.01
    for pattern, label in (
        (re.compile(r"现价\s*\$?\s*([\d,]+(?:\.\d+)?)\s*合适"), "现价"),
        (re.compile(r"等到\s*\$?\s*([\d,]+(?:\.\d+)?)\s*再(?:买|考虑)"), "等到"),
        (re.compile(r"低于\s*\$?\s*([\d,]+(?:\.\d+)?)\s*再买"), "低于"),
    ):
        for m in pattern.finditer(advice):
            try:
                price = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            if not (lo <= price <= hi):
                violations.append(
                    f"rule7_price_out_of_band: {label} ${price:.2f} not in "
                    f"[${lo:.2f}, ${hi:.2f}] (current=${current_price:.2f})"
                )


# ── Card-side helper: extract the stop-loss snippet for dedicated rendering ─


def extract_stop_loss_phrase(advice: str) -> str | None:
    """Return the '跌破 $XXX 就卖' substring, or None. Card renderer uses
    this to surface the stop on its own line with a 🛑 emoji."""
    m = _STOP_LOSS_PATTERN.search(advice)
    return m.group(0) if m else None
