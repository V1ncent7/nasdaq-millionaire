"""Offline regression checks for temporal isolation. No market or model calls."""
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts import backtest_ml as wf
from src.data import alpha_features, backtest


def history(bars, stocks=1):
    dates = pd.bdate_range("2023-01-02", periods=bars)
    return {f"S{i}": pd.DataFrame({"Close": 100 + np.arange(bars) + i}, index=dates)
            for i in range(stocks)}


class BacktestBoundaries(unittest.TestCase):
    def test_undated_snapshot_never_enters_training_or_prediction(self):
        # One symbol suffices to observe model inputs before portfolio selection.
        predictor = Mock()
        predictor.predict.return_value = [0.0]
        with patch.object(wf, "build_training_dataset", return_value=(range(200), [], [])) as build, \
                patch.object(wf, "train_model", return_value={"model": predictor}), \
                patch.object(alpha_features, "compute_alpha_features",
                             return_value=pd.Series({"ANLST_CONSENSUS": 0.0})):
            wf.run_walk_forward(history(180), {}, {"S0": {"ANLST_CONSENSUS": 0.98}},
                                None, None, train_days=140, test_days=40, step_days=40)
        self.assertFalse(build.call_args.kwargs.get("analyst_data"))
        self.assertEqual(predictor.predict.call_args.args[0]["ANLST_CONSENSUS"].item(), 0.0)

    def test_skipped_windows_advance_and_respect_the_left_boundary(self):
        for expanding, expected in [(True, [140, 160, 180]), (False, [140, 140, 140])]:
            with self.subTest(expanding=expanding):
                sizes = []

                def small_sample(frames, **kwargs):
                    sizes.append(len(frames["S0"]))
                    if len(sizes) > 3:
                        raise SystemExit("repeated training window")
                    return [], [], []

                with patch.object(wf, "build_training_dataset", side_effect=small_sample):
                    wf.run_walk_forward(history(200), {}, {}, None, None, train_days=140,
                                        test_days=20, step_days=20, expanding=expanding)
                self.assertEqual(sizes, expected)

    def test_holdout_keeps_full_dates_and_purges_unrealised_returns(self):
        # 31 signal dates, each with 10 symbols. A 70% row split cuts day 22.
        # Stop at prediction to inspect the exact features supplied to LightGBM.
        class StopAtPrediction(Exception):
            pass

        model = Mock()
        model.predict.side_effect = StopAtPrediction
        lgb = Mock()
        lgb.LGBMRegressor.return_value = model

        def features(frame, **kwargs):
            return pd.Series({"bar": len(frame) - 1})

        with patch.dict(sys.modules, {"lightgbm": lgb}), \
                patch.object(backtest, "compute_alpha_features", side_effect=features), \
                self.assertRaises(StopAtPrediction):
            backtest.BacktestEngine()._compute_signals_ml(history(450, 10))
        train = model.fit.call_args.args[0]
        test = model.predict.call_args.args[0]
        self.assertEqual(test["bar"].min(), 330)
        self.assertEqual(len(test), 100)
        self.assertEqual(len(train), 190)
        self.assertLess(train["bar"].max() + 20, test["bar"].min())

    @staticmethod
    def _replay(frames):
        model = Mock()
        model.predict.side_effect = lambda row: [row["ROC_20"].iloc[0]]

        def features(frame, **kwargs):
            return pd.Series({"ROC_20": frame.Close.iloc[-1]})

        with patch.object(wf, "build_training_dataset", return_value=(range(200), [], [])), \
                patch.object(wf, "train_model", return_value={"model": model}), \
                patch.object(alpha_features, "compute_alpha_features", side_effect=features):
            return wf.run_walk_forward(frames, {}, None, None, None,
                                       train_days=140, test_days=40, step_days=40, hold_days=20)

    def test_future_tail_cannot_remove_the_top_pick(self):
        frames = history(180, stocks=13)
        full = self._replay(frames).iloc[0]
        # Remove only data strictly later than the prediction and its first ten days.
        frames["S12"] = frames["S12"].iloc[:151]
        replay = self._replay(frames)
        cut = replay.iloc[0]
        self.assertEqual(full.n_symbols, 13)
        self.assertEqual(cut.n_symbols, full.n_symbols)
        self.assertEqual(cut.top_symbols, full.top_symbols)
        self.assertEqual(cut.top_symbols.split(",")[0], "S12")
        self.assertEqual(cut.n_priced, 12)
        self.assertEqual(cut.unpriced_symbols, "S12")
        self.assertTrue(np.isfinite(full.net_return))
        self.assertTrue(pd.isna(cut.net_return))
        self.assertTrue(pd.isna(cut.mkt_return))
        with self.assertLogs(wf.logger, level="WARNING") as logs:
            wf.print_summary(replay)
        self.assertIn("incomplete", " ".join(logs.output))

    def test_missing_exit_quote_does_not_shift_to_a_later_session(self):
        frames = history(180, stocks=13)
        frames["S0"] = frames["S0"].drop(frames["S0"].index[160])
        row = self._replay(frames).iloc[0]
        self.assertEqual(row.unpriced_symbols, "S0")
        self.assertTrue(np.isfinite(row.net_return))  # S0 is outside the top 10
        self.assertTrue(pd.isna(row.excess_return))
        self.assertTrue(pd.isna(row.ic))

    def test_stale_price_on_decision_day_is_not_a_quote(self):
        frames = history(180, stocks=13)
        frames["S12"] = frames["S12"].drop(frames["S12"].index[140])
        row = self._replay(frames).iloc[0]
        self.assertEqual(row.n_symbols, 12)
        self.assertNotIn("S12", row.top_symbols.split(","))
        self.assertEqual(row.n_priced, 12)

    def test_summary_requires_contiguous_holding_periods_for_annual_metrics(self):
        rows = self._replay(history(220, stocks=13))
        self.assertEqual(len(rows), 2)
        with self.assertLogs(wf.logger, level="INFO") as logs:
            wf.print_summary(rows)
        self.assertIn("metrics withheld", " ".join(logs.output))
        self.assertNotIn("Ann. return:", " ".join(logs.output))
        rows.loc[1, "pred_date"] = rows.loc[0, "exit_date"]
        with self.assertLogs(wf.logger, level="INFO") as logs:
            wf.print_summary(rows)
        self.assertIn("Ann. return:", " ".join(logs.output))
