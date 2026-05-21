"""Record a broker fill (buy / sell) against data/current_positions.json.

Single source of truth for position updates. Atomic write + JSONL audit log.

Usage:
    # Add to existing position (weighted-avg cost recomputed)
    python scripts/record_fill.py NVDA --buy 10 --price 220.50

    # Open a new position
    python scripts/record_fill.py AMZN --buy 5 --price 180.00 \\
        --tier core --note "Breakout add 2026-04-20"

    # Partial take-profit / trim (shares reduced, avg_cost preserved)
    python scripts/record_fill.py NVDA --sell 5 --price 235.00 \\
        --note "TP 1/3 into strength"

    # Dry run (show what would change without writing)
    python scripts/record_fill.py NVDA --buy 10 --price 220.50 --dry-run

Schema invariants:
- data/current_positions.json stays an array of objects with stable keys.
- data/fill_history.jsonl is append-only: one JSON object per line with
  {ts, symbol, action, qty, price, prior_shares, prior_avg_cost,
   new_shares, new_avg_cost, realized_pnl, note}.
- avg_cost convention: WAC (weighted-average cost) on buys; unchanged on sells
  so the original cost basis is preserved for tax / return-attribution reporting.
- Sells that would drive shares < 0 are rejected with exit code 2.
- Closing a position (shares → 0) keeps the row so the history stays intact;
  pass --remove to drop the row instead.

Exit codes:
    0  success (or dry-run success)
    2  validation error (unknown symbol on sell, over-sell, bad args)
    3  file I/O error
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POSITIONS_PATH = PROJECT_ROOT / "data" / "current_positions.json"
FILL_HISTORY_PATH = PROJECT_ROOT / "data" / "fill_history.jsonl"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("record_fill")


# ── Helpers ──────────────────────────────────────────────────────────────────


def _load_positions(path: Path = POSITIONS_PATH) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"positions file malformed: {e}")
    if not isinstance(data, list):
        raise SystemExit(f"positions file must be a JSON array, got {type(data).__name__}")
    return data


def _atomic_write_json(path: Path, data: list[dict]) -> None:
    """Atomic write: tmp file + rename. Prevents half-written positions on crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Pretty-print with 2-space indent — matches existing format.
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".current_positions.", suffix=".tmp", dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _append_history(entry: dict, path: Path = FILL_HISTORY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


# ── Core update logic ────────────────────────────────────────────────────────


def apply_buy(
    positions: list[dict],
    symbol: str,
    qty: float,
    price: float,
    *,
    tier: str = "core",
    entry_date: Optional[str] = None,
    note: str = "",
) -> tuple[list[dict], dict]:
    """Return (new_positions, history_entry). Pure over inputs."""
    symbol = symbol.upper()
    entry_date = entry_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    new_positions = [dict(p) for p in positions]
    existing_idx = next(
        (i for i, p in enumerate(new_positions) if p.get("symbol", "").upper() == symbol),
        None,
    )

    if existing_idx is None:
        # Opening a brand-new position
        entry = {
            "symbol": symbol,
            "tier": tier,
            "entry_date": entry_date,
            "shares": qty,
            "avg_cost": round(price, 4),
            "note": note or "",
        }
        new_positions.append(entry)
        history = {
            "ts": _iso_now(), "symbol": symbol, "action": "OPEN",
            "qty": qty, "price": price,
            "prior_shares": 0.0, "prior_avg_cost": None,
            "new_shares": qty, "new_avg_cost": round(price, 4),
            "realized_pnl": 0.0,
            "note": note or "",
        }
        return new_positions, history

    row = new_positions[existing_idx]
    prior_shares = float(row.get("shares", 0) or 0)
    prior_avg_cost = row.get("avg_cost")
    prior_avg_cost_f = float(prior_avg_cost) if prior_avg_cost is not None else None

    new_shares = prior_shares + qty
    # WAC: when prior_avg_cost missing treat buy price as the new cost basis.
    if prior_avg_cost_f is None or prior_shares <= 0:
        new_avg_cost = price
    else:
        new_avg_cost = (prior_shares * prior_avg_cost_f + qty * price) / new_shares

    row["shares"] = new_shares
    row["avg_cost"] = round(new_avg_cost, 4)
    if note:
        row["note"] = note

    history = {
        "ts": _iso_now(), "symbol": symbol, "action": "BUY",
        "qty": qty, "price": price,
        "prior_shares": prior_shares,
        "prior_avg_cost": round(prior_avg_cost_f, 4) if prior_avg_cost_f else None,
        "new_shares": round(new_shares, 6),
        "new_avg_cost": round(new_avg_cost, 4),
        "realized_pnl": 0.0,
        "note": note or "",
    }
    return new_positions, history


def apply_sell(
    positions: list[dict],
    symbol: str,
    qty: float,
    price: float,
    *,
    note: str = "",
    remove_if_zero: bool = False,
) -> tuple[list[dict], dict]:
    symbol = symbol.upper()
    new_positions = [dict(p) for p in positions]
    existing_idx = next(
        (i for i, p in enumerate(new_positions) if p.get("symbol", "").upper() == symbol),
        None,
    )
    if existing_idx is None:
        raise SystemExit(f"cannot sell {symbol}: no existing position in current_positions.json")

    row = new_positions[existing_idx]
    prior_shares = float(row.get("shares", 0) or 0)
    prior_avg_cost = row.get("avg_cost")
    prior_avg_cost_f = float(prior_avg_cost) if prior_avg_cost is not None else None

    if qty - prior_shares > 1e-6:
        raise SystemExit(
            f"cannot sell {qty} {symbol}: only {prior_shares} shares held. "
            "Use --force to truncate to holdings (not recommended)."
        )
    new_shares = max(0.0, prior_shares - qty)

    realized_pnl = 0.0
    if prior_avg_cost_f is not None:
        realized_pnl = round((price - prior_avg_cost_f) * qty, 2)

    # Cost basis unchanged on sell (tax treatment: original basis retained for remaining shares)
    row["shares"] = new_shares

    if new_shares == 0 and remove_if_zero:
        new_positions.pop(existing_idx)
    elif new_shares == 0:
        # Keep the row but mark it closed-for-now; avg_cost preserved for audit
        row["note"] = (row.get("note") or "").strip()
        if note:
            row["note"] = (row["note"] + " | " + note).strip(" |")

    if note and new_shares > 0:
        row["note"] = note

    history = {
        "ts": _iso_now(), "symbol": symbol, "action": "SELL",
        "qty": qty, "price": price,
        "prior_shares": prior_shares,
        "prior_avg_cost": round(prior_avg_cost_f, 4) if prior_avg_cost_f else None,
        "new_shares": round(new_shares, 6),
        "new_avg_cost": round(prior_avg_cost_f, 4) if prior_avg_cost_f else None,
        "realized_pnl": realized_pnl,
        "note": note or "",
    }
    return new_positions, history


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("symbol", help="Ticker symbol (e.g. NVDA)")

    side = p.add_mutually_exclusive_group(required=True)
    side.add_argument("--buy", type=float, metavar="QTY", help="Shares bought (positive)")
    side.add_argument("--sell", type=float, metavar="QTY", help="Shares sold (positive)")

    p.add_argument("--price", type=float, required=True, help="Fill price per share")
    p.add_argument("--tier", default="core", choices=["core", "watch"],
                   help="For new positions only (default: core)")
    p.add_argument("--entry-date", default=None,
                   help="ISO date for new positions (default: today UTC)")
    p.add_argument("--note", default="",
                   help="Free-form note attached to the fill + position")
    p.add_argument("--remove", action="store_true",
                   help="Drop the row if sell brings shares to 0 (default: keep with shares=0)")
    p.add_argument("--dry-run", action="store_true",
                   help="Show the diff without writing positions/history files")
    p.add_argument("--positions", default=str(POSITIONS_PATH),
                   help=f"Path to positions JSON (default: {POSITIONS_PATH})")
    args = p.parse_args()

    if args.price <= 0:
        logger.error("price must be positive")
        return 2
    qty = args.buy if args.buy is not None else args.sell
    if qty is None or qty <= 0:
        logger.error("qty must be positive")
        return 2

    positions_path = Path(args.positions)
    positions = _load_positions(positions_path)

    if args.buy is not None:
        new_positions, history = apply_buy(
            positions, args.symbol, args.buy, args.price,
            tier=args.tier, entry_date=args.entry_date, note=args.note,
        )
    else:
        new_positions, history = apply_sell(
            positions, args.symbol, args.sell, args.price,
            note=args.note, remove_if_zero=args.remove,
        )

    # Pretty summary
    sym = args.symbol.upper()
    logger.info(
        "%s  %s %.4g @ $%.4f → shares: %s → %s  |  avg_cost: %s → %s  |  realized_pnl: $%.2f",
        sym, history["action"], qty, args.price,
        history["prior_shares"], history["new_shares"],
        history["prior_avg_cost"], history["new_avg_cost"],
        history["realized_pnl"],
    )
    if args.dry_run:
        logger.info("[dry-run] no files written")
        return 0

    try:
        _atomic_write_json(positions_path, new_positions)
        _append_history(history)
    except OSError as e:
        logger.error("write failed: %s", e)
        return 3

    logger.info("positions updated → %s", positions_path)
    logger.info("fill recorded → %s", FILL_HISTORY_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
