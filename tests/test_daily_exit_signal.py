"""Tests for the daily breadth-collapse exit-signal monitor.

The `evaluate_breadth` function is the hot path — it's what cron / live
trading will call each day. Each test pins one invariant of the contract:

  - Empty portfolio → GO (no exits to trigger on).
  - All positions healthy → GO.
  - Enough positions below peak → FLATTEN.
  - Threshold sharp edge → just below fires GO, just above fires FLATTEN.
  - `as_of` pin actually clips the window.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.daily_exit_signal import (   # noqa: E402
    BreadthVerdict,
    PositionState,
    evaluate_breadth,
)


def _series(dates: list[str], prices: list[float]) -> pd.Series:
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    return pd.Series(prices, index=idx)


class TestEvaluateBreadth:
    def test_empty_positions_returns_go(self):
        verdict = evaluate_breadth(
            [], {}, dd_threshold=0.10, fraction_threshold=0.6,
        )
        assert verdict.verdict == "GO"
        assert verdict.n_positions == 0
        assert verdict.drawdown_share == 0.0

    def test_all_positions_healthy_returns_go(self):
        """Two positions both above their entry peak → no DD → GO."""
        p1 = PositionState("AAPL", pd.Timestamp("2026-04-01"))
        p2 = PositionState("NVDA", pd.Timestamp("2026-04-01"))
        closes = {
            "AAPL": _series(
                ["2026-04-01", "2026-04-02", "2026-04-03"],
                [100, 102, 105],
            ),
            "NVDA": _series(
                ["2026-04-01", "2026-04-02", "2026-04-03"],
                [50, 51, 52],
            ),
        }
        v = evaluate_breadth(
            [p1, p2], closes, dd_threshold=0.10, fraction_threshold=0.6,
        )
        assert v.verdict == "GO"
        assert v.n_drawdown == 0

    def test_majority_below_peak_triggers_flatten(self):
        """3 positions, 2 are −15 % from peak, 1 healthy → 2/3 > 0.6 → FLATTEN."""
        positions = [
            PositionState("A", pd.Timestamp("2026-04-01")),
            PositionState("B", pd.Timestamp("2026-04-01")),
            PositionState("C", pd.Timestamp("2026-04-01")),
        ]
        closes = {
            "A": _series(["2026-04-01", "2026-04-03"], [100, 85]),  # −15 %
            "B": _series(["2026-04-01", "2026-04-03"], [100, 84]),  # −16 %
            "C": _series(["2026-04-01", "2026-04-03"], [100, 103]), # +3 %
        }
        v = evaluate_breadth(
            positions, closes, dd_threshold=0.10, fraction_threshold=0.6,
        )
        assert v.verdict == "FLATTEN"
        assert v.n_drawdown == 2
        assert pytest.approx(v.drawdown_share, abs=1e-9) == 2 / 3

    def test_threshold_sharp_edge_fraction(self):
        """60 % threshold: 3/5 = 0.6 → FLATTEN. 2/5 = 0.4 → GO.

        Pins the `>=` semantics explicitly: exactly-at-threshold fires.
        """
        # 5 positions, 3 below peak by 20 %, 2 healthy — share = 0.6, fires.
        fire_positions = [PositionState(f"S{i}", pd.Timestamp("2026-04-01"))
                          for i in range(5)]
        fire_closes = {
            **{f"S{i}": _series(["2026-04-01", "2026-04-03"], [100, 80])
               for i in range(3)},
            **{f"S{i}": _series(["2026-04-01", "2026-04-03"], [100, 105])
               for i in range(3, 5)},
        }
        v_fire = evaluate_breadth(
            fire_positions, fire_closes,
            dd_threshold=0.10, fraction_threshold=0.6,
        )
        assert v_fire.verdict == "FLATTEN"

        # 5 positions, 2 below peak by 20 %, 3 healthy — share = 0.4, GO.
        go_closes = {
            **{f"S{i}": _series(["2026-04-01", "2026-04-03"], [100, 80])
               for i in range(2)},
            **{f"S{i}": _series(["2026-04-01", "2026-04-03"], [100, 105])
               for i in range(2, 5)},
        }
        v_go = evaluate_breadth(
            fire_positions, go_closes,
            dd_threshold=0.10, fraction_threshold=0.6,
        )
        assert v_go.verdict == "GO"

    def test_peak_computed_from_entry_forward_only(self):
        """A crash that happened BEFORE entry must not count — peak starts
        from entry_date. Construction: stock was at 200 pre-entry, entered
        at 100, now at 95. DD vs post-entry peak = 100 → -5 %, not 200 → -52 %.
        """
        p = PositionState("X", pd.Timestamp("2026-04-01"))
        closes = {
            "X": _series(
                ["2026-03-01", "2026-03-15", "2026-04-01", "2026-04-03"],
                [200, 180, 100, 95],
            ),
        }
        v = evaluate_breadth(
            [p], closes, dd_threshold=0.10, fraction_threshold=0.5,
        )
        # Post-entry peak = 100 → today 95 = −5 % → under the 10% bar → GO.
        assert v.verdict == "GO"
        assert v.n_drawdown == 0

    def test_as_of_clips_future_data(self):
        """as_of should exclude bars beyond the pinned date.

        Construction: stock at 100 on day-of-entry, recovers to 120 later.
        With as_of pinned to day 2 (stock at 88, −12 %), we should fire;
        without as_of, the latest bar is +20 % so we should GO.
        """
        p = PositionState("Y", pd.Timestamp("2026-04-01"))
        closes = {
            "Y": _series(
                ["2026-04-01", "2026-04-02", "2026-04-05"],
                [100, 88, 120],
            ),
        }
        # With as_of = 2026-04-02: today=88, peak=100 → DD=-12% → fires.
        v = evaluate_breadth(
            [p], closes,
            dd_threshold=0.10, fraction_threshold=0.5,
            as_of=pd.Timestamp("2026-04-02"),
        )
        assert v.verdict == "FLATTEN"

        # Without as_of: latest bar is +20 %, should GO.
        v_now = evaluate_breadth(
            [p], closes,
            dd_threshold=0.10, fraction_threshold=0.5,
        )
        assert v_now.verdict == "GO"

    def test_cost_mode_flips_verdict_when_peak_triggers_but_cost_does_not(self):
        """Peak-DD triggers on 2/3 (66%) but cost-DD triggers on 0/3 (0%).
        With trigger_on='cost', verdict is GO; with 'peak', verdict is FLATTEN.
        This is the user's real-world case: price pulled back from a post-entry
        rally but remains profitable vs avg_cost → no real loss → don't flatten.
        """
        positions = [
            PositionState("A", pd.Timestamp("2026-04-01"), avg_cost=80.0),
            PositionState("B", pd.Timestamp("2026-04-01"), avg_cost=80.0),
            PositionState("C", pd.Timestamp("2026-04-01"), avg_cost=100.0),
        ]
        # Post-entry: ran to 110 then pulled back to 90 → peak-DD = -18%,
        # cost-DD = (90-80)/80 = +12.5% (gain, not loss).
        closes = {
            "A": _series(["2026-04-01", "2026-04-02", "2026-04-03"], [100, 110, 90]),
            "B": _series(["2026-04-01", "2026-04-02", "2026-04-03"], [100, 110, 90]),
            # C: flat
            "C": _series(["2026-04-01", "2026-04-03"], [100, 102]),
        }
        v_peak = evaluate_breadth(
            positions, closes, dd_threshold=0.10, fraction_threshold=0.6,
            trigger_on="peak",
        )
        assert v_peak.verdict == "FLATTEN"
        assert v_peak.n_drawdown == 2
        assert v_peak.n_cost_loss == 0

        v_cost = evaluate_breadth(
            positions, closes, dd_threshold=0.10, fraction_threshold=0.6,
            trigger_on="cost",
        )
        assert v_cost.verdict == "GO"
        assert v_cost.n_drawdown == 2   # peak metric still counts
        assert v_cost.n_cost_loss == 0  # cost metric is clean
        assert v_cost.trigger_on == "cost"

    def test_cost_mode_triggers_on_actual_loss(self):
        """Three positions all down ≥ 10% vs avg_cost → cost-share = 100%
        → FLATTEN in cost mode. Peak-DD may also trigger, but the important
        part is that cost-mode alone fires on real losses."""
        positions = [
            PositionState("A", pd.Timestamp("2026-04-01"), avg_cost=100.0),
            PositionState("B", pd.Timestamp("2026-04-01"), avg_cost=100.0),
            PositionState("C", pd.Timestamp("2026-04-01"), avg_cost=100.0),
        ]
        closes = {
            "A": _series(["2026-04-01", "2026-04-03"], [100, 85]),  # −15%
            "B": _series(["2026-04-01", "2026-04-03"], [100, 88]),  # −12%
            "C": _series(["2026-04-01", "2026-04-03"], [100, 87]),  # −13%
        }
        v = evaluate_breadth(
            positions, closes, dd_threshold=0.10, fraction_threshold=0.6,
            trigger_on="cost",
        )
        assert v.verdict == "FLATTEN"
        assert v.n_cost_loss == 3
        assert pytest.approx(v.cost_loss_share, abs=1e-9) == 1.0

    def test_cost_mode_degrades_to_peak_when_no_avg_cost(self):
        """If no positions have avg_cost, cost-mode silently falls back to
        peak-mode rather than never firing."""
        positions = [
            PositionState("A", pd.Timestamp("2026-04-01")),  # no avg_cost
            PositionState("B", pd.Timestamp("2026-04-01")),
        ]
        closes = {
            "A": _series(["2026-04-01", "2026-04-03"], [100, 80]),
            "B": _series(["2026-04-01", "2026-04-03"], [100, 80]),
        }
        v = evaluate_breadth(
            positions, closes, dd_threshold=0.10, fraction_threshold=0.6,
            trigger_on="cost",
        )
        # Degrades to peak — both are −20% from peak, so FLATTEN fires.
        assert v.verdict == "FLATTEN"
        assert v.trigger_on == "peak"
        assert v.n_cost_loss == 0

    def test_both_mode_is_intersection(self):
        """'both' requires peak-share AND cost-share to meet the threshold.
        Peak alone or cost alone won't fire."""
        positions = [
            PositionState("A", pd.Timestamp("2026-04-01"), avg_cost=50.0),
            PositionState("B", pd.Timestamp("2026-04-01"), avg_cost=50.0),
        ]
        # Both rallied to 100 then pulled back to 80 → peak-DD = -20%,
        # cost-DD = +60% — peak triggers, cost does NOT.
        closes = {
            "A": _series(["2026-04-01", "2026-04-02", "2026-04-03"], [50, 100, 80]),
            "B": _series(["2026-04-01", "2026-04-02", "2026-04-03"], [50, 100, 80]),
        }
        v_peak = evaluate_breadth(
            positions, closes, dd_threshold=0.10, fraction_threshold=0.6,
            trigger_on="peak",
        )
        assert v_peak.verdict == "FLATTEN"

        v_both = evaluate_breadth(
            positions, closes, dd_threshold=0.10, fraction_threshold=0.6,
            trigger_on="both",
        )
        assert v_both.verdict == "GO"  # cost doesn't trigger → intersection fails

    def test_missing_symbols_do_not_crash(self):
        """If yfinance returned no data for a symbol, it just drops out of
        the count — we don't artificially trigger FLATTEN from missing data.
        """
        positions = [
            PositionState("HAVE", pd.Timestamp("2026-04-01")),
            PositionState("MISSING", pd.Timestamp("2026-04-01")),
        ]
        closes = {
            "HAVE": _series(["2026-04-01", "2026-04-03"], [100, 80]),  # −20 %
        }
        v = evaluate_breadth(
            positions, closes, dd_threshold=0.10, fraction_threshold=0.5,
        )
        # Only HAVE was scored → 1/1 → 100 % → FLATTEN.
        assert v.verdict == "FLATTEN"
        assert v.n_positions == 1
        assert v.n_drawdown == 1
