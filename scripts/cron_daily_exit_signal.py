"""Cron entrypoint — daily Breadth-Collapse exit-signal monitor with
Feishu push and JSONL history logging.

Designed to be invoked once per trading day, after 15:30 ET close:

    crontab -e
    30 16 * * 1-5  cd /path/to/Nasdaq-Millionaire && \\
        .venv/bin/python scripts/cron_daily_exit_signal.py \\
        --positions data/current_positions.json \\
        >> logs/exit_signal.log 2>&1

What it does:
  1. Loads current positions (same JSON schema as daily_exit_signal.py).
  2. Runs the breadth-collapse evaluator (same pure function).
  3. Appends one record per day to `data/exit_signal_log.jsonl`
     (consumed by the dashboard live-ops tab).
  4. Optionally pushes the verdict to Feishu via `FeishuNotifier`
     (skips silently if `FEISHU_WEBHOOK_URL` is unset).

Exit code:
  - 0 on GO
  - 1 on FLATTEN (so cron / downstream scripts can key off it)
  - 2 on config/data error

Design choices:
  - Wraps, does not replace, `evaluate_breadth` — keeps the unit-tested
    pure function as the single source of truth.
  - Feishu push is best-effort: a webhook failure never masks the
    exit-code signal.
  - JSONL append (not overwrite) so historical reconstruction is free.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.daily_exit_signal import (  # noqa: E402
    _fetch_closes,
    _load_positions,
    BreadthVerdict,
    evaluate_breadth,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cron_daily_exit_signal")


LOG_PATH = PROJECT_ROOT / "data" / "exit_signal_log.jsonl"


def _append_log_record(
    verdict: BreadthVerdict,
    dd_threshold: float,
    fraction_threshold: float,
    as_of: pd.Timestamp,
    positions_path: Path,
) -> None:
    """Append one JSONL record to the history log.

    Schema v2 (dashboard depends on these keys — don't rename without a
    migration):
      {
        "ts_utc": ISO-8601,
        "as_of": YYYY-MM-DD,
        "verdict": "GO" | "FLATTEN",
        "trigger_on": "peak" | "cost" | "both",
        "n_positions": int,
        "n_drawdown": int,              # peak-DD count
        "drawdown_share": float,        # peak-DD share
        "n_cost_loss": int,             # cost-DD count (new)
        "cost_loss_share": float,       # cost-DD share (new)
        "dd_threshold": float,
        "fraction_threshold": float,
        "positions": [{"symbol": str, "dd": float, "cost_dd": float|null}, ...],
        "positions_file": str
      }
    """
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cost_map = dict(verdict.cost_details)
    position_rows = [
        {
            "symbol": sym,
            "dd": round(dd, 4),
            "cost_dd": (round(cost_map[sym], 4) if sym in cost_map else None),
        }
        for sym, dd in verdict.details
    ]
    record = {
        "ts_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "as_of": as_of.strftime("%Y-%m-%d"),
        "verdict": verdict.verdict,
        "trigger_on": verdict.trigger_on,
        "n_positions": verdict.n_positions,
        "n_drawdown": verdict.n_drawdown,
        "drawdown_share": round(verdict.drawdown_share, 4),
        "n_cost_loss": verdict.n_cost_loss,
        "cost_loss_share": round(verdict.cost_loss_share, 4),
        "dd_threshold": dd_threshold,
        "fraction_threshold": fraction_threshold,
        "positions": position_rows,
        "positions_file": str(positions_path),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("Appended log record → %s", LOG_PATH)


def _push_feishu(
    verdict: BreadthVerdict,
    dd_threshold: float,
    fraction_threshold: float,
    as_of: pd.Timestamp,
) -> bool:
    """Best-effort Feishu webhook push. Returns True on success.

    Builds an interactive card directly rather than going through
    FeishuNotifier.build_card (which expects a FinalRecommendation).
    """
    webhook_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    if not webhook_url:
        logger.info("FEISHU_WEBHOOK_URL unset — skipping feishu push")
        return False

    try:
        import httpx
    except ImportError:
        logger.warning("httpx not installed; cannot push to feishu")
        return False

    is_flatten = verdict.verdict == "FLATTEN"
    color = "red" if is_flatten else "green"
    emoji = "🔴" if is_flatten else "🟢"
    verdict_cn = "全部平仓" if is_flatten else "继续持有"
    trigger_cn = {
        "peak": "峰值-DD", "cost": "成本-DD", "both": "双指标",
    }.get(verdict.trigger_on, verdict.trigger_on)

    lines = [
        f"**{emoji} {verdict.verdict} — {verdict_cn}**",
        "",
        f"**评估日期:** {as_of.strftime('%Y-%m-%d')}",
        f"**触发模式:** {trigger_cn}  (阈值 {fraction_threshold:.0%} 持仓 × DD ≥ {dd_threshold:.0%})",
        f"**持仓数:** {verdict.n_positions}",
        f"**峰值-DD 触发:** {verdict.n_drawdown} / {verdict.n_positions}  ({verdict.drawdown_share:.1%})",
    ]
    if verdict.cost_details:
        lines.append(
            f"**成本-DD 触发:** {verdict.n_cost_loss} / {len(verdict.cost_details)}  "
            f"({verdict.cost_loss_share:.1%})"
        )

    if verdict.details:
        cost_map = dict(verdict.cost_details)
        lines.append("")
        lines.append("**各持仓回撤（峰值 / 成本）:**")
        for sym, dd in sorted(verdict.details, key=lambda x: x[1]):
            peak_flag = "⚠️" if dd <= -dd_threshold else "  "
            cost_dd = cost_map.get(sym)
            if cost_dd is None:
                lines.append(f"{peak_flag} `{sym}` peak {dd * 100:+.2f}%")
            else:
                cost_flag = "⚠️" if cost_dd <= -dd_threshold else "  "
                lines.append(
                    f"{peak_flag} `{sym}` peak {dd * 100:+.2f}%  |  "
                    f"{cost_flag} cost {cost_dd * 100:+.2f}%"
                )

    card = {
        "header": {
            "title": {
                "tag": "plain_text",
                "content": f"{emoji} 每日退出信号 — {verdict.verdict}",
            },
            "template": color,
        },
        "elements": [
            {"tag": "markdown", "content": "\n".join(lines)},
        ],
    }

    payload: dict = {"msg_type": "interactive", "card": card}
    # Webhook signing (same scheme as src/notify/feishu.py)
    secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip()
    if secret:
        import base64
        import hashlib
        import hmac
        import time
        ts = str(int(time.time()))
        string_to_sign = f"{ts}\n{secret}"
        hmac_code = hmac.new(
            string_to_sign.encode("utf-8"), digestmod=hashlib.sha256,
        ).digest()
        payload["timestamp"] = ts
        payload["sign"] = base64.b64encode(hmac_code).decode("utf-8")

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
    p.add_argument("--positions", type=Path, required=True,
                   help="JSON file with current open positions.")
    p.add_argument("--breadth-dd", type=float, default=0.10)
    p.add_argument("--breadth-fraction", type=float, default=0.60)
    p.add_argument("--lookback-buffer-days", type=int, default=7)
    p.add_argument("--as-of", type=str, default=None,
                   help="ISO date to pin evaluation day (default: today).")
    p.add_argument("--trigger-on", type=str, default="cost",
                   choices=["peak", "cost", "both"],
                   help="DD metric that gates FLATTEN. Default 'cost' — "
                        "use cost-basis DD so the monitor only fires on "
                        "real losses (user-facing). 'peak' is the legacy "
                        "momentum-exhaustion rule the 21y backtest used.")
    p.add_argument("--no-push", action="store_true",
                   help="Skip Feishu push (log + stdout only).")
    p.add_argument("--no-log", action="store_true",
                   help="Skip JSONL log append (dry-run).")
    args = p.parse_args()

    try:
        positions = _load_positions(args.positions)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Failed to load positions: %s", e)
        return 2

    if not positions:
        logger.info("No open positions — nothing to monitor.")
        print("GO")
        return 0

    end: pd.Timestamp = pd.Timestamp.today().normalize()
    if args.as_of:
        end = pd.Timestamp(args.as_of).tz_localize(None)
    earliest = min(p.entry_date for p in positions)

    logger.info(
        "Fetching closes for %d symbols (%s to %s)...",
        len(positions), earliest.date(), end.date(),
    )
    closes = _fetch_closes(
        sorted({p.symbol for p in positions}),
        start=earliest - pd.Timedelta(days=args.lookback_buffer_days),
        end=end,
    )

    verdict = evaluate_breadth(
        positions, closes,
        dd_threshold=args.breadth_dd,
        fraction_threshold=args.breadth_fraction,
        as_of=end if args.as_of else None,
        trigger_on=args.trigger_on,
    )

    logger.info(
        "Breadth check (trigger=%s): peak %d/%d (%.0f%%) · cost %d/%d (%.0f%%) → %s",
        verdict.trigger_on,
        verdict.n_drawdown, verdict.n_positions, verdict.drawdown_share * 100,
        verdict.n_cost_loss, len(verdict.cost_details),
        verdict.cost_loss_share * 100,
        verdict.verdict,
    )

    if not args.no_log:
        _append_log_record(
            verdict,
            dd_threshold=args.breadth_dd,
            fraction_threshold=args.breadth_fraction,
            as_of=end,
            positions_path=args.positions,
        )

    if not args.no_push:
        _push_feishu(
            verdict,
            dd_threshold=args.breadth_dd,
            fraction_threshold=args.breadth_fraction,
            as_of=end,
        )

    print(verdict.verdict)
    return 1 if verdict.verdict == "FLATTEN" else 0


if __name__ == "__main__":
    sys.exit(main())
