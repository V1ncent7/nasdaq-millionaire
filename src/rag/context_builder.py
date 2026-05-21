"""Markdown briefing builder for `MacroContext`.

The output is designed for direct injection into LLM system/user prompts:

    - Leads with the stress banner (NORMAL / ELEVATED / HIGH) so a skim-reading
      agent cannot miss the systemic-risk verdict.
    - Lists stress_reasons as concrete bullets the agent can cite.
    - Folds the four indicators into one compact table.
    - Appends up to N headlines only when present.
    - Omits any section whose data is unavailable — never pads with "n/a" rows.
"""

from __future__ import annotations

from typing import Optional

from ..data.models import MacroContext, MacroSeries

_STRESS_BANNER = {
    "HIGH": "🚨 Systemic Risk: **HIGH** — defensive posture required",
    "ELEVATED": "⚠️ Systemic Risk: **ELEVATED** — tighten risk controls",
    "NORMAL": "✅ Systemic Risk: **NORMAL** — standard risk posture",
}

_TREND_ARROW = {"rising": "↑", "falling": "↓", "flat": "→"}


def build_macro_briefing(
    ctx: Optional[MacroContext],
    *,
    max_headlines: int = 5,
) -> str:
    """Render `ctx` as a concise Markdown briefing for LLM agents.

    Returns an empty string if `ctx` is None or contains no usable data — the
    caller can then decide whether to inject the section at all.
    """
    if ctx is None or ctx.data_quality == "empty":
        return ""

    lines: list[str] = [
        "## Daily Macro Briefing",
        "",
        f"### {_STRESS_BANNER.get(ctx.stress_level, ctx.stress_level)}",
    ]

    if ctx.stress_reasons:
        lines.append("")
        lines.extend(f"- {reason}" for reason in ctx.stress_reasons)

    indicator_rows = _indicator_rows(ctx)
    if indicator_rows:
        lines += [
            "",
            "### Indicators (current · 30d change · trend)",
            "",
            "| Indicator | Current | 30d Δ | Trend |",
            "|---|---|---|---|",
        ]
        lines.extend(indicator_rows)

    headline_rows = _headline_rows(ctx, max_headlines)
    if headline_rows:
        lines += ["", "### Top Macro Headlines", ""]
        lines.extend(headline_rows)

    lines += ["", f"_Data quality: {ctx.data_quality}; fetched {ctx.fetched_at:%Y-%m-%d %H:%M}_"]
    return "\n".join(lines).rstrip() + "\n"


# ----------------------------------------------------------------------

def _indicator_rows(ctx: MacroContext) -> list[str]:
    rows: list[str] = []
    for label, series, unit in (
        ("VIX", ctx.vix, ""),
        ("DGS10 (10Y yield)", ctx.dgs10, "%"),
        ("DGS2 (2Y yield)", ctx.dgs2, "%"),
        ("10Y2Y spread", ctx.spread_10y2y, "pp"),
    ):
        if series is None or series.current is None:
            continue
        rows.append(_format_row(label, series, unit))
    return rows


def _format_row(label: str, s: MacroSeries, unit: str) -> str:
    current = f"{s.current:+.2f}{unit}" if unit == "pp" else f"{s.current:.2f}{unit}"

    if s.change_30d_abs is None:
        delta = "—"
    else:
        abs_str = f"{s.change_30d_abs:+.2f}{unit or ''}"
        if s.change_30d_pct is not None:
            delta = f"{abs_str} ({s.change_30d_pct:+.1%})"
        else:
            delta = abs_str

    arrow = _TREND_ARROW.get(s.trend or "", "")
    trend = f"{s.trend} {arrow}".strip() if s.trend else "—"
    return f"| {label} | {current} | {delta} | {trend} |"


def _headline_rows(ctx: MacroContext, limit: int) -> list[str]:
    out: list[str] = []
    for idx, h in enumerate(ctx.headlines[:limit], start=1):
        if not h.title:
            continue
        src = f" — _{h.source}_" if h.source else ""
        out.append(f"{idx}. **{h.title.strip()}**{src}")
    return out
