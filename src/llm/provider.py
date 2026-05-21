import json
import logging
from abc import ABC, abstractmethod
from typing import Type, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):

    @abstractmethod
    def analyze(
        self,
        system_prompt: str,
        user_message: str,
        response_model: Type[T],
    ) -> T:
        ...

    @abstractmethod
    def chat(self, system_prompt: str, user_message: str) -> str:
        """Simple text-to-text completion without structured output."""
        ...

    @abstractmethod
    def get_model_name(self) -> str:
        ...

    @staticmethod
    def _extract_json(text: str) -> dict:
        """Try to extract a JSON object from text that may contain markdown fences."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines).strip()
        return json.loads(text)
