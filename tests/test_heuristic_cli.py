"""Offline dispatch checks for both heuristic backtest entry points."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import patch

import main as cli
from scripts import walk_forward


class HeuristicCliTests(unittest.TestCase):
    def test_main_uses_selected_symbols_and_configured_hold(self):
        config = {"watchlist": [{"symbol": "OTHER"}], "backtest": {"hold_days": 37}}
        argv = ["main.py", "--backtest", "--backtest-mode", "heuristic",
                "--backtest-symbols", "abc", "xyz"]
        with patch.object(sys, "argv", argv), patch.object(cli.os, "chdir"), \
                patch.object(cli, "load_dotenv"), patch.object(cli, "setup_logging"), \
                patch.object(cli, "load_config", return_value=config), \
                patch.object(walk_forward.WalkForwardEngine, "run", autospec=True) as run:
            cli.main()
        run.assert_called_once()
        engine, symbols = run.call_args.args
        self.assertEqual(symbols, ["ABC", "XYZ"])
        self.assertEqual(engine.hold_days, 37)

    def test_standalone_reads_validated_watchlist_dicts(self):
        config = {"watchlist": [{"symbol": "ABC"}, {"symbol": "XYZ"}]}
        with patch.object(sys, "argv", ["walk_forward.py"]), \
                patch("src.config.load_and_validate_config", return_value=config), \
                patch.object(walk_forward.WalkForwardEngine, "run", autospec=True) as run:
            walk_forward.main()
        run.assert_called_once()
        self.assertEqual(run.call_args.args[1], ["ABC", "XYZ"])

    def test_explicit_symbols_bypass_watchlist_and_keep_window_overrides(self):
        argv = ["walk_forward.py", "--symbols", "XYZ", "--step-months", "2"]
        with patch.object(sys, "argv", argv), \
                patch("src.config.load_and_validate_config") as load, \
                patch.object(walk_forward.WalkForwardEngine, "run", autospec=True) as run:
            walk_forward.main()
        load.assert_not_called()
        engine, symbols = run.call_args.args
        self.assertEqual(symbols, ["XYZ"])
        self.assertEqual(engine.step_months, 2)

    def test_report_distinguishes_zero_metrics_from_missing_results(self):
        zero = walk_forward.FoldResult(
            fold_idx=1, train_start="2021-01-01", train_end="2023-01-01",
            test_start="2023-01-01", test_end="2023-07-01",
            optimal_buy_threshold=55, optimal_sell_threshold=40,
            train_accuracy_pct=50.0, oos_accuracy_pct=0.0, oos_sharpe=0.0,
            oos_ic=0.0, oos_n_signals=12, oos_avg_return_pct=-0.5,
        )
        missing = replace(zero, fold_idx=2, oos_accuracy_pct=None, oos_n_signals=0,
                          oos_sharpe=None, oos_ic=None, oos_avg_return_pct=None)
        engine = walk_forward.WalkForwardEngine()
        output = io.StringIO()
        with redirect_stdout(output):
            engine._print_report(engine._aggregate([zero, missing]))
        report = output.getvalue()
        self.assertEqual(report.count("SKIPPED"), 1)
        self.assertIn("OOS: 0.0%", report)
        self.assertEqual(report.count("Sharpe=0.0"), 2)
        self.assertEqual(report.count("IC=0.0"), 2)
        self.assertIn("OOS/IS ratio=0.0", report)
        self.assertIn("Stability=N/A", report)
