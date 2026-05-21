"""Quant vs LLM conflict detector.

Given a `PositionAction` (from the deterministic quant signal layer) and a
`FinalRecommendation` (from the LLM pipeline), decide:

  1. Is there a material disagreement?
  2. If yes, which side should the operator follow?
  3. How should the operator execute the trade (final_action + scale factor)?

## The conflict table

     Quant ↓  /  LLM →         STRONG_BUY  BUY  HOLD  SELL  STRONG_SELL
     ─────────────────────     ──────────  ───  ────  ────  ───────────
     ADD                        ok          ok   warn  conflict  conflict
     TAKE_PROFIT                warn        warn ok    ok        ok
     STOP_LOSS                  conflict    conflict ok  ok      ok
     HOLD                       warn (LLM wants add, quant passes)   ok

## Decision rules (unambiguous — no LLM ties)

* **STOP_LOSS is a mechanical tripwire**: cost_dd ≤ -15% is a hard rule.
  Quant wins unconditionally → execute the exit.
* **TAKE_PROFIT requires momentum rollover** (already computed by quant). If
  quant says TP, execute even if LLM disagrees — the trigger is objective.
* **ADD requires BOTH sides bullish** AND tier=core. If LLM says SELL/STRONG_SELL
  OR HOLD (no clear bullish signal), ADD is cancelled → downgrade to HOLD. Retail-UX
  rule: "when in doubt, don't buy" beats half-sized hedged entries.
* **HOLD + LLM STRONG_BUY** is a warning, not an action. Quant defers; operator
  may choose to add manually. No change to the scheduled action.

## Output envelope

The detector returns a `ConflictAssessment` with:

  - final_action   : the action the operator should execute today (may differ
                     from either quant.action or llm.action_advice)
  - scale_factor   : 0.0–1.0 multiplier on the quant-recommended size
                     (1.0 = full, 0.5 = half, 0.0 = cancel)
  - conflict_level : "none" | "minor" | "major"
  - winner         : "quant" | "llm" | "agreement"
  - reason         : one-line operator-facing explanation
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from src.data.models import FinalRecommendation, Signal

logger = logging.getLogger(__name__)


_BULLISH_SIGNALS = {Signal.STRONG_BUY.value, Signal.BUY.value}
_BEARISH_SIGNALS = {Signal.SELL.value, Signal.STRONG_SELL.value}


@dataclass(frozen=True)
class ConflictAssessment:
    """Output of the conflict detector — drives Feishu card emoji + executor."""

    final_action: str              # STOP_LOSS | TAKE_PROFIT | ADD | HOLD
    scale_factor: float            # 0.0–1.0 multiplier on quant-recommended size
    conflict_level: str            # none | minor | major
    winner: str                    # quant | llm | agreement
    reason: str                    # one-line Chinese explanation
    quant_action: str              # pass-through
    llm_signal: Optional[str]      # pass-through
    llm_action_advice: Optional[str]  # pass-through


def _llm_is_bullish(rec: FinalRecommendation) -> bool:
    return rec.signal.value in _BULLISH_SIGNALS


def _llm_is_bearish(rec: FinalRecommendation) -> bool:
    return rec.signal.value in _BEARISH_SIGNALS


def detect(
    quant_action: str,
    llm_rec: Optional[FinalRecommendation],
) -> ConflictAssessment:
    """Compare quant verdict + LLM verdict → operator execution envelope.

    If `llm_rec` is None (LLM skipped or failed), defer to quant entirely.
    """
    if llm_rec is None:
        return ConflictAssessment(
            final_action=quant_action,
            scale_factor=1.0,
            conflict_level="none",
            winner="quant",
            reason="LLM 分析缺失 — 采用量化信号。",
            quant_action=quant_action,
            llm_signal=None,
            llm_action_advice=None,
        )

    llm_signal = llm_rec.signal.value
    llm_action = llm_rec.action_advice

    # ── STOP_LOSS: mechanical, quant wins ────────────────────────────────────
    if quant_action == "STOP_LOSS":
        if _llm_is_bullish(llm_rec):
            return ConflictAssessment(
                final_action="STOP_LOSS",
                scale_factor=1.0,
                conflict_level="major",
                winner="quant",
                reason=f"量化止损线已触发(cost_dd 突破阈值);LLM 仍看多({llm_signal}) 但止损规则优先,坚决清仓。",
                quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
            )
        return ConflictAssessment(
            final_action="STOP_LOSS", scale_factor=1.0, conflict_level="none",
            winner="agreement" if _llm_is_bearish(llm_rec) else "quant",
            reason="量化 + LLM 一致止损。" if _llm_is_bearish(llm_rec) else "量化止损触发 — 机械执行。",
            quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
        )

    # ── TAKE_PROFIT: mechanical + momentum rollover, quant wins ──────────────
    if quant_action == "TAKE_PROFIT":
        if _llm_is_bullish(llm_rec):
            # LLM says keep running — do a partial trim instead of full TP
            return ConflictAssessment(
                final_action="TAKE_PROFIT",
                scale_factor=0.5,
                conflict_level="minor",
                winner="quant",
                reason=f"量化动量拐头触发止盈;LLM 仍看好后市({llm_signal}),分批减半而非清仓。",
                quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
            )
        return ConflictAssessment(
            final_action="TAKE_PROFIT", scale_factor=1.0, conflict_level="none",
            winner="agreement" if _llm_is_bearish(llm_rec) else "quant",
            reason="量化止盈触发 — 分批兑现利润。",
            quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
        )

    # ── ADD: needs BOTH sides bullish ────────────────────────────────────────
    if quant_action == "ADD":
        if _llm_is_bearish(llm_rec):
            return ConflictAssessment(
                final_action="HOLD",
                scale_factor=0.0,
                conflict_level="major",
                winner="llm",
                reason=f"量化评分达标建议加仓,但 LLM 质性分析看空({llm_signal}) — 取消加仓,观望。",
                quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
            )
        if llm_rec.signal.value == Signal.HOLD.value:
            # LLM neutral — no clear bullish signal, so we do NOT add.
            # Retail-UX rule: "when in doubt, don't buy" > half-sized hedged entry.
            # The operator sees a HOLD with a divergence note, not a half-filled position.
            return ConflictAssessment(
                final_action="HOLD",
                scale_factor=0.0,
                conflict_level="minor",
                winner="llm",
                reason="量化建议加仓,但 LLM 分析中性无明确看多 — 放弃本次加仓,等共识明朗。",
                quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
            )
        # Both bullish — full add
        return ConflictAssessment(
            final_action="ADD", scale_factor=1.0, conflict_level="none",
            winner="agreement",
            reason="量化 + LLM 一致看多,足额加仓。",
            quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
        )

    # ── HOLD: LLM strong signal is advisory only ─────────────────────────────
    if quant_action == "HOLD":
        if llm_rec.signal.value == Signal.STRONG_BUY.value:
            return ConflictAssessment(
                final_action="HOLD",
                scale_factor=1.0,
                conflict_level="minor",
                winner="quant",
                reason="量化无触发(HOLD),LLM STRONG_BUY — 参考 LLM 观点但按计划持有,等量化信号确认。",
                quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
            )
        if llm_rec.signal.value == Signal.STRONG_SELL.value:
            return ConflictAssessment(
                final_action="HOLD",
                scale_factor=1.0,
                conflict_level="minor",
                winner="quant",
                reason="量化无触发(HOLD),LLM STRONG_SELL — 建议人工复核是否存在新负面信号。",
                quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
            )
        return ConflictAssessment(
            final_action="HOLD", scale_factor=1.0, conflict_level="none", winner="agreement",
            reason="量化 + LLM 一致持有。",
            quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
        )

    # ── Unknown quant_action — bubble through unchanged ──────────────────────
    logger.warning("Unknown quant_action %r — returning passthrough", quant_action)
    return ConflictAssessment(
        final_action=quant_action, scale_factor=1.0, conflict_level="none", winner="quant",
        reason=f"未知量化动作 {quant_action} — 透传。",
        quant_action=quant_action, llm_signal=llm_signal, llm_action_advice=llm_action,
    )
