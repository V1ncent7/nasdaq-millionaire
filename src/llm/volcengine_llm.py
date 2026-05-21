import json
import logging
import os
from typing import Type, TypeVar

from pydantic import BaseModel

from .provider import LLMProvider

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class VolcengineProvider(LLMProvider):
    """Volcengine (火山引擎) Doubao model provider using the Ark SDK."""

    def __init__(self, model: str = "doubao-pro", max_tokens: int = 4096, temperature: float = 0.3, endpoint_id: str | None = None):
        # Use endpoint ID from env if available (ep-xxx format required by Ark)
        self.endpoint_id = endpoint_id or os.getenv("ARK_ENDPOINT_ID", "")
        self.model = self.endpoint_id or model
        self.max_tokens = max_tokens
        self.temperature = temperature

        from volcenginesdkarkruntime import Ark
        import httpx as _httpx

        base_url = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
        self.client = Ark(
            base_url=base_url,
            timeout=_httpx.Timeout(timeout=120.0, connect=10.0),
        )  # reads ARK_API_KEY from env

    def get_model_name(self) -> str:
        return self.model

    def chat(self, system_prompt: str, user_message: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content

    def analyze(self, system_prompt: str, user_message: str, response_model: Type[T]) -> T:
        schema = response_model.model_json_schema()
        schema_instructions = (
            "You MUST respond with a valid JSON object matching this schema exactly. "
            "Do NOT include any text outside the JSON. No markdown fences, no explanation.\n\n"
            f"JSON Schema:\n{json.dumps(schema, indent=2)}"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": f"{system_prompt}\n\n{schema_instructions}"},
                {"role": "user", "content": user_message},
            ],
        )

        raw = response.choices[0].message.content
        data = self._extract_json(raw)
        return response_model.model_validate(data)
