"""Unit tests for scripts/record_fill.py — WAC math, sell protection, new-position."""
from __future__ import annotations

import pytest

from scripts.record_fill import apply_buy, apply_sell


def test_buy_adds_to_existing_position_recomputes_wac():
    positions = [{"symbol": "NVDA", "tier": "core", "entry_date": "2026-01-15",
                  "shares": 40, "avg_cost": 183.66, "note": "Nvidia"}]
    new_positions, history = apply_buy(positions, "NVDA", 10, 220.50)
    row = next(p for p in new_positions if p["symbol"] == "NVDA")
    assert row["shares"] == 50.0
    # WAC: (40*183.66 + 10*220.5) / 50 = (7346.4 + 2205) / 50 = 191.028
    assert row["avg_cost"] == 191.028
    assert history["action"] == "BUY"
    assert history["prior_shares"] == 40
    assert history["new_shares"] == 50
    assert history["realized_pnl"] == 0.0


def test_buy_opens_new_position():
    positions = [{"symbol": "NVDA", "tier": "core", "entry_date": "2026-01-15",
                  "shares": 40, "avg_cost": 183.66, "note": ""}]
    new_positions, history = apply_buy(positions, "AMZN", 3, 180.0, note="breakout")
    amzn = next(p for p in new_positions if p["symbol"] == "AMZN")
    assert amzn["shares"] == 3
    assert amzn["avg_cost"] == 180.0
    assert amzn["tier"] == "core"
    assert amzn["note"] == "breakout"
    assert history["action"] == "OPEN"
    assert history["prior_shares"] == 0.0


def test_sell_reduces_shares_preserves_cost_basis():
    positions = [{"symbol": "NVDA", "tier": "core", "entry_date": "2026-01-15",
                  "shares": 50, "avg_cost": 191.028, "note": ""}]
    new_positions, history = apply_sell(positions, "NVDA", 5, 235.00)
    row = next(p for p in new_positions if p["symbol"] == "NVDA")
    assert row["shares"] == 45.0
    assert row["avg_cost"] == 191.028  # cost basis preserved
    # Realized: (235 - 191.028) * 5 = 219.86
    assert history["action"] == "SELL"
    assert abs(history["realized_pnl"] - 219.86) < 0.01


def test_over_sell_rejected():
    positions = [{"symbol": "NVDA", "tier": "core", "entry_date": "2026-01-15",
                  "shares": 40, "avg_cost": 183.66, "note": ""}]
    with pytest.raises(SystemExit, match=r"only 40\.0"):
        apply_sell(positions, "NVDA", 999, 220.50)


def test_sell_unknown_symbol_rejected():
    with pytest.raises(SystemExit, match="no existing position"):
        apply_sell([], "FAKE", 10, 100.0)


def test_sell_to_zero_preserves_row_by_default():
    positions = [{"symbol": "AMZN", "tier": "core", "entry_date": "2026-04-19",
                  "shares": 3, "avg_cost": 180.0, "note": "test"}]
    new_positions, _ = apply_sell(positions, "AMZN", 3, 200.0)
    amzn = next(p for p in new_positions if p["symbol"] == "AMZN")
    assert amzn["shares"] == 0.0


def test_sell_to_zero_removes_row_with_flag():
    positions = [{"symbol": "AMZN", "tier": "core", "entry_date": "2026-04-19",
                  "shares": 3, "avg_cost": 180.0, "note": ""}]
    new_positions, _ = apply_sell(positions, "AMZN", 3, 200.0, remove_if_zero=True)
    assert not any(p["symbol"] == "AMZN" for p in new_positions)


def test_buy_missing_avg_cost_uses_fill_price():
    # Edge case: existing row without avg_cost (e.g., seed data lacking cost basis)
    positions = [{"symbol": "XLE", "tier": "core", "entry_date": "2026-01-15",
                  "shares": 10, "note": ""}]
    new_positions, _ = apply_buy(positions, "XLE", 5, 60.0)
    row = next(p for p in new_positions if p["symbol"] == "XLE")
    assert row["avg_cost"] == 60.0
    assert row["shares"] == 15.0
