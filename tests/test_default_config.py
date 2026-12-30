"""Exercise the shipped settings without credentials, market data or an LLM."""
import unittest
from pathlib import Path

import yaml

from src.config import BacktestConfig, DualLLMConfig, LLMConfig, load_and_validate_config


class DefaultConfigTest(unittest.TestCase):
    def test_shipped_settings_load_without_losing_provider_or_window(self):
        path = Path(__file__).resolve().parents[1] / "config" / "settings.yaml"
        expected = yaml.safe_load(path.read_text())
        actual = load_and_validate_config(str(path))
        provider = expected["llm"]["provider"]
        self.assertEqual(actual["llm"]["provider"], provider)
        for key in ("model", "max_tokens"):
            self.assertEqual(actual["llm"][provider][key], expected["llm"][provider][key])
        for key in ("hold_days", "step_days"):
            self.assertEqual(actual["backtest"][key], expected["backtest"][key])

    def test_provider_config_round_trip(self):
        llm = {"provider": "deepseek", "deepseek": {"base_url": "https://example.org"}}
        cfg = LLMConfig.model_validate(llm)
        self.assertEqual(cfg.deepseek.base_url, "https://example.org")
        self.assertEqual(DualLLMConfig(deep_provider="deepseek").deep_provider, "deepseek")

    def test_invalid_settings_still_rejected(self):
        for model, bad in (
            (LLMConfig, {"provider": "typo"}),
            (LLMConfig, {"deepseek": {"max_tokens": 0}}),
            (BacktestConfig, {"step_days": 0}),
            (BacktestConfig, {"step_days": 253}),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                model.model_validate(bad)
