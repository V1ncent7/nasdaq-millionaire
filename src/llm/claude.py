import logging
from typing import Type, TypeVar

import anthropic
from pydantic import BaseModel

from .provider import LLMProvider

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class ClaudeProvider(LLMProvider):

    def __init__(self, model: str = "claude-sonnet-4-20250514", max_tokens: int = 4096, temperature: float = 0.3):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = anthropic.Anthropic()

    def get_model_name(self) -> str:
        return self.model

    def chat(self, system_prompt: str, user_message: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text

    def analyze(self, system_prompt: str, user_message: str, response_model: Type[T]) -> T:
        tool = {
            "name": "analysis_output",
            "description": "Structured analysis output",
            "input_schema": response_model.model_json_schema(),
        }

        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
            tools=[tool],
            tool_choice={"type": "tool", "name": "analysis_output"},
        )

        for block in response.content:
            if block.type == "tool_use":
                return response_model.model_validate(block.input)

        raise ValueError("Claude did not return a tool_use block")
