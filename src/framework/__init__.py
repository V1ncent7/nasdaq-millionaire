"""CC_Test-inspired framework for declarative agent role and workflow management."""

from .role import Role, RoleSkill, RoleLoader
from .context import Artifact, AnalysisContext
from .workflow import Workflow, WorkflowStep, WorkflowExecutor

__all__ = [
    "Role", "RoleSkill", "RoleLoader",
    "Artifact", "AnalysisContext",
    "Workflow", "WorkflowStep", "WorkflowExecutor",
]
