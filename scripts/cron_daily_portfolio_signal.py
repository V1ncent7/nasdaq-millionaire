"""Cron entrypoint — daily portfolio signal (regime + 4-way actions + scanner).

Supersedes `cron_daily_exit_signal.py` (which produced the legacy
breadth-collapse FLATTEN/GO verdict). The new signal carries:

  1. Market regime (SPY DD → size_multiplier)
  2. Per-position 4-way action (STOP_LOSS / TAKE_PROFIT / ADD / HOLD)
  3. Top-N BUY candidates from a watchlist, with overlap flagging

All three are logged to data/daily_signal_log.jsonl (one record/day)
and pushed to Feishu as an interactive card if webhook is configured.

Crontab suggestion:
    30 16 * * 1-5  cd /path/to/Nasdaq-Millionaire && \\
        .venv/bin/python scripts/cron_daily_portfolio_signal.py \\
        >> logs/daily_signal.log 2>&1

Exit code:
  - 0 if no STOP_LOSS fires
  - 1 if any STOP_LOSS fires (downstream cron can act on it)
  - 2 on config error
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env so manual / launchd runs both pick up DEEPSEEK_API_KEY,
# FEISHU_WEBHOOK_URL, etc. launchd plist only injects PATH; without
# this, a fresh shell run fails on `_create_single_provider`.
load_dotenv(PROJECT_ROOT / ".env")

from scripts.daily_portfolio_signal import (  # noqa: E402
    DEFAULT_ADD_SCORE_THRESHOLD,
    DEFAULT_STOP_THRESHOLD,
    DEFAULT_TAKE_PROFIT_THRESHOLD,
    DailySignal,
    PositionAction,
    PositionInfo,
    evaluate_portfolio,
    signal_to_dict,
)
from scripts.market_scanner import (  # noqa: E402
    BuyCandidate,
    candidate_to_dict,
    load_watchlist,
    scan_watchlist,
)
from scripts.quant_llm_conflict import ConflictAssessment, detect  # noqa: E402
from scripts.feishu_card import build_card  # noqa: E402
from scripts.action_plan import ExecutionPlan, compute_plan  # noqa: E402
from src.data.models import FinalRecommendation, PositionContext  # noqa: E402

# Portfolio NAV default when config missing; overridden per-run by load_config_nav().
_DEFAULT_NAV_FALLBACK = 100_000.0


def _load_portfolio_nav() -> float:
    """Resolve NAV from config/settings.yaml (same path AnalysisPipeline uses)."""
    try:
        import yaml
        cfg_path = PROJECT_ROOT / "config" / "settings.yaml"
        if not cfg_path.exists():
            return _DEFAULT_NAV_FALLBACK
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        strat_nav = cfg.get("strategy", {}).get("portfolio_nav")
        if strat_nav is not None:
            return float(strat_nav)
        return float(cfg.get("stress_test", {}).get("portfolio_nav", _DEFAULT_NAV_FALLBACK))
    except Exception as e:
        logger.warning("Failed to read portfolio NAV from config: %s — using fallback", e)
        return _DEFAULT_NAV_FALLBACK


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cron_daily_portfolio_signal")

# Silence yfinance's ERROR noise for known-benign 404/401 codes. The
# pipeline already skips these symbols via `_INDEX_SYMBOLS` and yfinance
# auto-retries the crumb; logging them as ERROR obscures real failures.
from src.logging_filters import install_benign_yfinance_suppressor  # noqa: E402
install_benign_yfinance_suppressor()

POSITIONS_PATH = PROJECT_ROOT / "data" / "current_positions.json"
WATCHLIST_PATH = PROJECT_ROOT / "data" / "watchlist.json"
LOG_PATH = PROJECT_ROOT / "data" / "daily_signal_log.jsonl"


def _load_positions() -> list[PositionInfo]:
    raw = json.loads(POSITIONS_PATH.read_text(encoding="utf-8"))
    positions: list[PositionInfo] = []
    for row in raw:
        avg_cost = row.get("avg_cost")
        try:
            avg_cost_f = float(avg_cost) if avg_cost is not None else None
            if avg_cost_f is not None and avg_cost_f <= 0:
                avg_cost_f = None
        except (TypeError, ValueError):
            avg_cost_f = None
        tier = str(row.get("tier", "core")).lower()
        if tier not in ("core", "watch"):
            logger.warning(
                "Invalid tier %r for %s — defaulting to 'core'. Valid: core | watch",
                tier, row.get("symbol"),
            )
            tier = "core"
        positions.append(PositionInfo(
            symbol=str(row["symbol"]).upper(),
            entry_date=pd.Timestamp(row["entry_date"]).tz_localize(None),
            avg_cost=avg_cost_f,
            shares=float(row.get("shares", 0) or 0),
            note=str(row.get("note", "")),
            tier=tier,
        ))
    return positions


def _fetch_history(
    symbols: list[str], days: int = 420, *,
    max_attempts: int = 4, backoff_base: float = 15.0,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """Return (closes, volumes) dicts keyed by symbol.

    Volumes feed the ADD-gate volume-confirmation check; closes drive the
    existing factor / regime math.

    Rate-limit resilience: yfinance occasionally returns partial results when
    Yahoo throttles. We retry the *missing* subset up to `max_attempts` times
    with backoff (15s, 30s, 60s). Symbols whose history comes back on the
    first try are cached and not re-requested.
    """
    import time as _time

    if not symbols:
        return {}, {}
    try:
        import yfinance as yf
    except Exception as e:
        logger.warning("yfinance import failed: %s", e)
        return {}, {}

    closes: dict[str, pd.Series] = {}
    volumes: dict[str, pd.Series] = {}
    end = datetime.today()
    start = end - timedelta(days=days)
    start_s = start.strftime("%Y-%m-%d")
    end_s = (end + timedelta(days=1)).strftime("%Y-%m-%d")

    def _extract(df, col: str, store: dict[str, pd.Series], syms: list[str]) -> None:
        if isinstance(df.columns, pd.MultiIndex) and col in df.columns.get_level_values(0):
            series_grp = df[col]
            for sym in syms:
                if sym in series_grp.columns:
                    s = series_grp[sym].dropna().astype(float)
                    if len(s):
                        s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                        store[sym] = s
        elif col in df.columns and len(syms) == 1:
            s = df[col].dropna().astype(float)
            if len(s):
                s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                store[syms[0]] = s

    pending = list(symbols)
    for attempt in range(max_attempts):
        try:
            df = yf.download(
                pending, start=start_s, end=end_s,
                auto_adjust=True, progress=False, group_by="column",
            )
        except Exception as e:
            logger.warning("yfinance attempt %d failed: %s", attempt + 1, e)
            df = None

        if df is not None and not df.empty:
            _extract(df, "Close", closes, pending)
            _extract(df, "Volume", volumes, pending)

        missing = [s for s in symbols if s not in closes]
        if not missing:
            break
        if attempt < max_attempts - 1:
            wait = backoff_base * (2 ** attempt)
            logger.warning(
                "yfinance partial: %d/%d symbols missing after attempt %d — "
                "retrying %d symbols in %.0fs",
                len(missing), len(symbols), attempt + 1, len(missing), wait,
            )
            _time.sleep(wait)
            pending = missing
        else:
            logger.warning(
                "yfinance gave up after %d attempts — %d symbols unresolved: %s",
                max_attempts, len(missing), ", ".join(sorted(missing))[:200],
            )

    return closes, volumes


def _position_context_for(
    action: PositionAction, portfolio_total_mv: float,
) -> PositionContext:
    """Translate a PositionAction (quant verdict) into a PositionContext (LLM prompt).

    The state field is bucketed off of cost_dd so strategist prompts can apply
    the right Step-7 template (EXISTING_PROFIT vs EXISTING_LOSS vs EXISTING_FLAT).
    tier is carried straight through from the position row.
    """
    cost_dd = action.cost_dd
    if cost_dd is None:
        state = "EXISTING_FLAT"
    elif cost_dd >= 0.05:
        state = "EXISTING_PROFIT"
    elif cost_dd <= -0.05:
        state = "EXISTING_LOSS"
    else:
        state = "EXISTING_FLAT"

    pct_nav = None
    if portfolio_total_mv > 0:
        pct_nav = action.market_value / portfolio_total_mv

    return PositionContext(
        state=state,
        tier=action.tier,
        shares=action.shares,
        avg_cost=action.avg_cost,
        cost_dd=cost_dd,
        current_pct_of_nav=pct_nav,
    )


def _run_llm_enrichment(
    signal: DailySignal,
    candidates: list[BuyCandidate],
    top_n_llm_candidates: int,
    skip: bool,
) -> tuple[dict[str, FinalRecommendation], dict[str, FinalRecommendation], dict[str, ConflictAssessment]]:
    """Return (llm_positions, llm_candidates, conflicts).

    Each return map is keyed by symbol. `skip=True` short-circuits to empty maps
    so the cron can still run quant-only when the LLM endpoint is unreachable.
    """
    if skip:
        logger.info("LLM enrichment disabled (--no-llm) — quant-only mode")
        conflicts = {a.symbol: detect(a.action, None) for a in signal.actions}
        return {}, {}, conflicts

    from scripts.llm_enrichment import enrich_batch  # lazy import: heavy deps

    # Build position LLM requests (every core-tier position; watch-tier skipped)
    position_requests: list[tuple[str, str, PositionContext | None]] = []
    for action in signal.actions:
        if action.tier != "core":
            continue
        pc = _position_context_for(action, signal.total_market_value)
        position_requests.append((action.symbol, "", pc))

    # Build candidate LLM requests (top-N new candidates, NEW_ENTRY context)
    candidate_requests: list[tuple[str, str, PositionContext | None]] = []
    for cand in candidates[:top_n_llm_candidates]:
        new_entry_ctx = PositionContext(state="NEW_ENTRY", tier="core")
        candidate_requests.append((cand.symbol, "", new_entry_ctx))

    logger.info(
        "Running LLM enrichment: %d positions + %d candidates",
        len(position_requests), len(candidate_requests),
    )

    llm_positions = enrich_batch(position_requests) if position_requests else {}
    llm_candidates = enrich_batch(candidate_requests) if candidate_requests else {}

    # Conflict detection — one per position, using quant action + LLM recommendation
    conflicts: dict[str, ConflictAssessment] = {}
    for action in signal.actions:
        rec = llm_positions.get(action.symbol)
        conflicts[action.symbol] = detect(action.action, rec)
        c = conflicts[action.symbol]
        if c.conflict_level != "none":
            logger.warning(
                "Conflict for %s: %s (quant=%s LLM=%s → final=%s × %.0f%%)",
                action.symbol, c.conflict_level, c.quant_action, c.llm_signal,
                c.final_action, c.scale_factor * 100,
            )

    return llm_positions, llm_candidates, conflicts


def _build_position_plans(
    signal: DailySignal,
    llm_positions: dict[str, FinalRecommendation],
    conflicts: dict[str, ConflictAssessment],
    portfolio_nav: float,
) -> dict[str, ExecutionPlan]:
    """One ExecutionPlan per position action (HOLD plans are included too; the
    card-builder filters them out for display). Keys off symbol."""
    plans: dict[str, ExecutionPlan] = {}
    regime_mult = signal.regime.size_multiplier
    for action in signal.actions:
        conflict = conflicts.get(action.symbol) or detect(action.action, None)
        rec = llm_positions.get(action.symbol)
        atr_pct = action.factor_score and None  # factor_score has no ATR; leave None for derived fallback
        sma_50 = None  # not plumbed through; derived fallback uses −2% / −4% bands
        plans[action.symbol] = compute_plan(
            action=action, llm_rec=rec, conflict=conflict,
            portfolio_nav=portfolio_nav, regime_size_multiplier=regime_mult,
            atr_pct=atr_pct, sma_50=sma_50,
        )
    return plans


def _build_candidate_plans(
    candidates: list[BuyCandidate],
    llm_candidates: dict[str, FinalRecommendation],
    regime_multiplier: float,
    portfolio_nav: float,
) -> dict[str, ExecutionPlan]:
    """For each new-buy candidate, build an NEW_BUY ExecutionPlan so the card
    shows concrete shares/entry/stop/target for scanner picks too."""
    plans: dict[str, ExecutionPlan] = {}
    for cand in candidates:
        llm_rec = llm_candidates.get(cand.symbol)
        # Build a fake PositionAction for the compute_plan call (0 shares, NEW_ENTRY context).
        from scripts.daily_portfolio_signal import PositionAction as _PA
        fake_action = _PA(
            symbol=cand.symbol, current_price=cand.current_price, shares=0.0,
            avg_cost=None, market_value=0.0, cost_dd=None, peak_dd=0.0,
            factor_score=cand.factor, action="ADD", reason=cand.rationale,
            note="", tier="core",
        )
        # Conflict is always trivial here: NEW_BUY + LLM positive → full scale
        # If LLM says SELL, cancel the buy (treat as HOLD with 0 scale).
        if llm_rec is None:
            # Without LLM context we still want a plan (just no narrative downstream)
            conflict = ConflictAssessment(
                final_action="NEW_BUY", scale_factor=1.0, conflict_level="none",
                winner="quant", reason="候选 LLM 分析缺失 — 按因子评分单独执行。",
                quant_action="ADD", llm_signal=None, llm_action_advice=None,
            )
        else:
            # Reuse the same detector but in "NEW" mode — map ADD→NEW_BUY on output
            from scripts.quant_llm_conflict import detect as _detect
            c = _detect("ADD", llm_rec)
            # Rewrite final_action from ADD → NEW_BUY for fresh candidates
            c = ConflictAssessment(
                final_action=("NEW_BUY" if c.final_action == "ADD" else c.final_action),
                scale_factor=c.scale_factor, conflict_level=c.conflict_level,
                winner=c.winner, reason=c.reason,
                quant_action=c.quant_action, llm_signal=c.llm_signal,
                llm_action_advice=c.llm_action_advice,
            )
            conflict = c

        plans[cand.symbol] = compute_plan(
            action=fake_action, llm_rec=llm_rec, conflict=conflict,
            portfolio_nav=portfolio_nav, regime_size_multiplier=regime_multiplier,
        )
    return plans


def _serialize_plan(plan: ExecutionPlan) -> dict:
    return {
        "action_type": plan.action_type,
        "shares_delta": plan.shares_delta,
        "dollars_delta": plan.dollars_delta,
        "pct_of_nav": plan.pct_of_nav,
        "entry_zones": [list(z) for z in plan.entry_zones],
        "stop_loss_price": plan.stop_loss_price,
        "stop_loss_pct": plan.stop_loss_pct,
        "price_target_low": plan.price_target_low,
        "price_target_mid": plan.price_target_mid,
        "price_target_high": plan.price_target_high,
        "take_profit_ladder": [list(t) for t in plan.take_profit_ladder],
        "notes": plan.notes,
    }


def _serialize_rec(rec: FinalRecommendation) -> dict:
    """Minimal JSON-safe view of a FinalRecommendation for the daily log."""
    return {
        "signal": rec.signal.value,
        "confidence": round(rec.confidence, 3),
        "action_advice": rec.action_advice,
        "price_target": rec.price_target,
        "price_target_low": rec.price_target_low,
        "price_target_high": rec.price_target_high,
        "technical_summary": rec.technical_summary,
        "fundamental_summary": rec.fundamental_summary,
        "sentiment_summary": rec.sentiment_summary,
        "beginner_advice": rec.beginner_advice,
        "catalysts": rec.catalysts,
        "conflict_with_quant": rec.conflict_with_quant,
        "conflict_reason": rec.conflict_reason,
        "divergence_note": rec.divergence_note,
    }


def _serialize_conflict(c: ConflictAssessment) -> dict:
    return {
        "final_action": c.final_action,
        "scale_factor": c.scale_factor,
        "conflict_level": c.conflict_level,
        "winner": c.winner,
        "reason": c.reason,
        "quant_action": c.quant_action,
        "llm_signal": c.llm_signal,
        "llm_action_advice": c.llm_action_advice,
    }


def _append_log(
    signal: DailySignal,
    candidates: list[BuyCandidate],
    llm_positions: dict[str, FinalRecommendation],
    llm_candidates: dict[str, FinalRecommendation],
    conflicts: dict[str, ConflictAssessment],
    position_plans: dict[str, ExecutionPlan],
    candidate_plans: dict[str, ExecutionPlan],
) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        **signal_to_dict(signal),
        "candidates": [candidate_to_dict(c) for c in candidates],
        "llm_positions": {s: _serialize_rec(r) for s, r in llm_positions.items()},
        "llm_candidates": {s: _serialize_rec(r) for s, r in llm_candidates.items()},
        "conflicts": {s: _serialize_conflict(c) for s, c in conflicts.items()},
        "position_plans": {s: _serialize_plan(p) for s, p in position_plans.items()},
        "candidate_plans": {s: _serialize_plan(p) for s, p in candidate_plans.items()},
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("Appended log record → %s", LOG_PATH)


def _push_feishu(
    signal: DailySignal,
    candidates: list[BuyCandidate],
    llm_positions: dict[str, FinalRecommendation],
    llm_candidates: dict[str, FinalRecommendation],
    conflicts: dict[str, ConflictAssessment],
    position_plans: dict[str, ExecutionPlan],
    candidate_plans: dict[str, ExecutionPlan],
    top_n_candidates: int = 3,
) -> bool:
    webhook_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    if not webhook_url:
        logger.info("FEISHU_WEBHOOK_URL unset — skipping feishu push")
        return False

    try:
        import httpx
    except ImportError:
        logger.warning("httpx not installed; cannot push to feishu")
        return False

    card = build_card(
        signal=signal,
        llm_by_symbol=llm_positions,
        candidates=candidates,
        candidate_llm_by_symbol=llm_candidates,
        conflicts=conflicts,
        top_n_candidates=top_n_candidates,
        position_plans=position_plans,
        candidate_plans=candidate_plans,
    )

    payload: dict = {"msg_type": "interactive", "card": card}
    secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip()
    if secret:
        import base64, hashlib, hmac, time
        ts = str(int(time.time()))
        sig_bytes = hmac.new(
            f"{ts}\n{secret}".encode("utf-8"), digestmod=hashlib.sha256,
        ).digest()
        payload["timestamp"] = ts
        payload["sign"] = base64.b64encode(sig_bytes).decode("utf-8")

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(webhook_url, json=payload)
            result = resp.json()
            ok = result.get("code") == 0 or result.get("StatusCode") == 0
            if ok:
                logger.info("Feishu push succeeded")
            else:
                logger.error("Feishu API error: %s", result)
            return ok
    except Exception as e:
        logger.error("Feishu push failed: %s", e)
        return False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stop-threshold", type=float,
                   default=DEFAULT_STOP_THRESHOLD)
    p.add_argument("--take-profit-threshold", type=float,
                   default=DEFAULT_TAKE_PROFIT_THRESHOLD)
    p.add_argument("--add-score-threshold", type=float,
                   default=DEFAULT_ADD_SCORE_THRESHOLD)
    p.add_argument("--top-n-candidates", type=int, default=5,
                   help="Max candidates returned by the scanner (pre-LLM)")
    p.add_argument("--top-n-llm-candidates", type=int, default=3,
                   help="How many scanner candidates get LLM enrichment")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--no-llm", action="store_true",
                   help="Skip LLM enrichment — run quant-only (fast, offline-capable)")
    args = p.parse_args()

    try:
        positions = _load_positions()
    except Exception as e:
        logger.error("Failed to load positions: %s", e)
        return 2
    if not positions:
        logger.info("No open positions — nothing to monitor.")
        return 0

    try:
        watchlist_syms, exposure_groups = load_watchlist(WATCHLIST_PATH)
    except Exception as e:
        logger.warning("Failed to load watchlist: %s — scanner disabled", e)
        watchlist_syms, exposure_groups = [], {}

    portfolio_syms = sorted({p.symbol for p in positions})
    universe = sorted(set(portfolio_syms + watchlist_syms + ["SPY"]))
    logger.info("Fetching history for %d symbols...", len(universe))
    history, history_volumes = _fetch_history(universe, days=420)

    spy = history.get("SPY")
    if spy is None or spy.empty:
        logger.error("SPY history unavailable — cannot compute regime")
        return 2

    signal = evaluate_portfolio(
        positions=positions,
        closes={s: history[s] for s in portfolio_syms if s in history},
        spy_closes=spy,
        stop_threshold=args.stop_threshold,
        take_profit_threshold=args.take_profit_threshold,
        add_score_threshold=args.add_score_threshold,
        volumes={s: history_volumes[s] for s in portfolio_syms if s in history_volumes},
    )

    candidates = scan_watchlist(
        closes={s: history[s] for s in watchlist_syms if s in history},
        regime=signal.regime,
        held_symbols=set(portfolio_syms),
        watchlist_symbols=watchlist_syms,
        exposure_groups=exposure_groups,
        top_n=args.top_n_candidates,
    )

    logger.info(
        "Regime: %s · multiplier %.2f · positions %d "
        "(🔴%d 🟠%d 🔵%d 🟢%d) · candidates %d",
        signal.regime.regime, signal.regime.size_multiplier,
        signal.n_positions, signal.n_stop_loss, signal.n_take_profit,
        signal.n_add, signal.n_hold, len(candidates),
    )

    # LLM enrichment — daily for every core-tier position, top-N for candidates.
    # Conflict detector resolves quant vs LLM before the Feishu card is built.
    llm_positions, llm_candidates, conflicts = _run_llm_enrichment(
        signal, candidates,
        top_n_llm_candidates=args.top_n_llm_candidates,
        skip=args.no_llm,
    )

    # Execution plans — concrete shares/$/entry zones/stop/target per symbol.
    portfolio_nav = _load_portfolio_nav()
    position_plans = _build_position_plans(signal, llm_positions, conflicts, portfolio_nav)
    candidate_plans = _build_candidate_plans(
        candidates[:args.top_n_llm_candidates], llm_candidates,
        regime_multiplier=signal.regime.size_multiplier,
        portfolio_nav=portfolio_nav,
    )

    # Per-plan summary line (makes the log grep-friendly for end-of-day review).
    # Use f-string to avoid interaction between `$` (literal) and `%,.0f` in the
    # logger's deferred %-formatting.
    for sym, plan in position_plans.items():
        if plan.action_type in ("ADD", "NEW_BUY", "TRIM", "TAKE_PROFIT", "STOP_LOSS", "EXIT"):
            note = (plan.notes[0] if plan.notes else "")
            logger.info(
                f"Plan {sym}: {plan.action_type} Δshares={plan.shares_delta:+.1f} · "
                f"${plan.dollars_delta:,.0f} · {note}"
            )

    if not args.no_log:
        _append_log(
            signal, candidates, llm_positions, llm_candidates, conflicts,
            position_plans, candidate_plans,
        )
    if not args.no_push:
        _push_feishu(
            signal, candidates, llm_positions, llm_candidates, conflicts,
            position_plans, candidate_plans,
            top_n_candidates=args.top_n_llm_candidates,
        )

    return 1 if signal.n_stop_loss > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
