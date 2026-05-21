"""Artifact-based context system for workflow data passing — CC_Test pattern."""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class Artifact:
    """A typed output produced by a workflow step."""

    id: str
    type: str  # e.g. "agent_analysis", "risk_assessment", "debate_result"
    data: Any  # Pydantic model or dict
    produced_by: str  # Step ID that produced this artifact
    timestamp: datetime = field(default_factory=datetime.now)


class AnalysisContext:
    """Accumulates artifacts from workflow steps — CC_Test ProjectContext pattern."""

    def __init__(self, symbol: str, company_name: str, config: dict):
        self.symbol = symbol
        self.company_name = company_name
        self.config = config
        self.artifacts: dict[str, Artifact] = {}
        self.created_at = datetime.now()

    def add_artifact(self, step_id: str, artifact: Artifact) -> None:
        self.artifacts[step_id] = artifact
        logger.debug(f"Artifact added: {step_id} ({artifact.type})")

    def get_artifact(self, step_id: str) -> Optional[Artifact]:
        return self.artifacts.get(step_id)

    def get_data(self, step_id: str) -> Any:
        """Shortcut: get the data payload from an artifact, or None."""
        artifact = self.artifacts.get(step_id)
        return artifact.data if artifact else None

    def has_artifact(self, step_id: str) -> bool:
        return step_id in self.artifacts

    def to_summary(self) -> str:
        """Serialize context state for LLM injection (CC_Test pattern)."""
        lines = [
            f"=== Analysis Context for {self.symbol} ({self.company_name}) ===",
            f"Steps completed: {len(self.artifacts)}",
        ]
        for step_id, artifact in self.artifacts.items():
            data_preview = str(artifact.data)[:100] if artifact.data else "None"
            lines.append(f"  [{step_id}] ({artifact.type}): {data_preview}")
        return "\n".join(lines)
