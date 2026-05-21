"""DeepSeek LLM provider — OpenAI-compatible endpoint.

API docs: https://api-docs.deepseek.com/

The DeepSeek API is OpenAI-compatible: same schema, same request shape, just a
different base_url and API key. The OpenAI Python SDK works unchanged.

Supported models:
  - "deepseek-v4-pro"   — V4 Pro (1.6T params / 49B active, 1M context,
                          released 2026-04-24). Thinking mode is on by
                          default and locked in via extra_body.
  - "deepseek-v4-flash" — V4 Flash (284B / 13B active). Lighter, faster.
  - "deepseek-chat"     — V3 series. Will retire on 2026-07-24 (aliases to
                          v4-flash after that date).
  - "deepseek-reasoner" — R1 reasoning model. Will retire on 2026-07-24.

For thinking-mode models (v4-pro / v4-flash with thinking on / reasoner)
we skip `temperature` and `response_format={'type':'json_object'}` — the
API rejects them in those modes.

Reads `DEEPSEEK_API_KEY` and optionally `DEEPSEEK_BASE_URL` from env.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Type, TypeVar

from pydantic import BaseModel

from .provider import LLMProvider

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class DeepSeekProvider(LLMProvider):
    """DeepSeek provider via OpenAI-compatible HTTP API."""

    def __init__(
        self,
        model: str = "deepseek-chat",
        max_tokens: int = 4096,
        temperature: float = 0.3,
        base_url: str | None = None,
        timeout: float = 120.0,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "openai package required for DeepSeekProvider — run "
                "`.venv/bin/pip install openai`"
            ) from e

        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY env var is empty — set it in .env before using "
                "the DeepSeek provider."
            )

        resolved_base_url = (
            base_url or os.getenv("DEEPSEEK_BASE_URL", "").strip() or "https://api.deepseek.com"
        )

        self.client = OpenAI(api_key=api_key, base_url=resolved_base_url, timeout=timeout)

    def get_model_name(self) -> str:
        return self.model

    def _is_thinking_model(self) -> bool:
        """Thinking-mode models (reasoner, v4-pro, v4-flash with thinking on)
        ignore `temperature` and reject `response_format={'type':'json_object'}`.
        Gate those parameters off for those models.

        Match is intentionally permissive — any model containing 'reasoner',
        'v4-pro', or 'v4-flash' in its name is treated as thinking-on. If we
        ever need a non-thinking v4-flash we'll add a `_thinking_disabled`
        knob then."""
        m = self.model.lower()
        return ("reasoner" in m) or ("v4-pro" in m) or ("v4-flash" in m)

    # Backwards-compatible alias (older callers / tests may use this name).
    _is_reasoner = _is_thinking_model

    def _thinking_extra_body(self) -> dict:
        """Explicit `thinking` toggle for v4 models. Default is enabled, but
        we set it explicitly so a future API default flip cannot silently
        downgrade the analyst stack to non-thinking mode."""
        if "v4-pro" in self.model.lower() or "v4-flash" in self.model.lower():
            return {"thinking": {"type": "enabled"}}
        return {}

    def chat(self, system_prompt: str, user_message: str) -> str:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        }
        if not self._is_thinking_model():
            kwargs["temperature"] = self.temperature
        extra = self._thinking_extra_body()
        if extra:
            kwargs["extra_body"] = extra
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    def analyze(
        self, system_prompt: str, user_message: str, response_model: Type[T],
    ) -> T:
        """Structured-output call. deepseek-chat supports
        `response_format={'type':'json_object'}`; thinking-mode models do not,
        so we rely on the schema prompt + post-hoc `_extract_json` instead."""
        schema = response_model.model_json_schema()
        schema_instructions = (
            "You MUST respond with a valid JSON object matching this schema exactly. "
            "Do NOT include any text outside the JSON. No markdown fences, no explanation.\n\n"
            f"JSON Schema:\n{json.dumps(schema, indent=2)}"
        )

        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": f"{system_prompt}\n\n{schema_instructions}"},
                {"role": "user", "content": user_message},
            ],
        }
        if not self._is_thinking_model():
            kwargs["temperature"] = self.temperature
            kwargs["response_format"] = {"type": "json_object"}
        extra = self._thinking_extra_body()
        if extra:
            kwargs["extra_body"] = extra

        response = self.client.chat.completions.create(**kwargs)
        raw = response.choices[0].message.content or ""
        data = self._extract_json(raw)
        return response_model.model_validate(data)
