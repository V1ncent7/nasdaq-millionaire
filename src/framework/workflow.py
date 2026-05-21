"""DAG-based workflow executor — CC_Test pattern adapted for stock analysis."""

import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from .context import AnalysisContext, Artifact

logger = logging.getLogger(__name__)


@dataclass
class WorkflowStep:
    """A single step in a workflow DAG."""

    id: str
    role: str
    skill: str
    depends_on: list[str] = field(default_factory=list)
    optional_depends: list[str] = field(default_factory=list)
    condition: str = ""  # e.g. "config.debate.enabled"
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)
    llm_tier: str = ""  # override role default


@dataclass
class Workflow:
    """A complete workflow definition."""

    name: str
    description: str
    steps: list[WorkflowStep]

    def get_step(self, step_id: str) -> Optional[WorkflowStep]:
        for step in self.steps:
            if step.id == step_id:
                return step
        return None


class WorkflowLoader:
    """Loads workflow definitions from YAML files."""

    @staticmethod
    def load(path: str | Path) -> Workflow:
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        steps = []
        for s in data.get("steps", []):
            steps.append(WorkflowStep(
                id=s["id"],
                role=s.get("role", ""),
                skill=s.get("skill", ""),
                depends_on=s.get("depends_on", []),
                optional_depends=s.get("optional_depends", []),
                condition=s.get("condition", ""),
                inputs=s.get("inputs", {}),
                outputs=s.get("outputs", []),
                llm_tier=s.get("llm_tier", ""),
            ))

        return Workflow(
            name=data.get("name", path.stem),
            description=data.get("description", ""),
            steps=steps,
        )


# Type alias for step handler functions
StepHandler = Callable[[AnalysisContext, dict[str, Any]], Any]


class WorkflowExecutor:
    """Executes a workflow DAG with dependency resolution and parallelization."""

    def __init__(
        self,
        workflow: Workflow,
        handlers: dict[tuple[str, str], StepHandler],
        config: dict,
        max_workers: int = 5,
        on_progress: Optional[Callable[[str, str], None]] = None,
    ):
        self.workflow = workflow
        self.handlers = handlers
        self.config = config
        self.max_workers = max_workers
        self.on_progress = on_progress  # callback(step_id, status_message)

    def execute(self, context: AnalysisContext) -> AnalysisContext:
        """Execute all workflow steps in dependency order."""
        layers = self._resolve_execution_order()
        skipped: set[str] = set()

        for layer_idx, layer in enumerate(layers):
            # Filter out steps whose conditions are not met
            runnable = []
            for step in layer:
                if step.condition and not self._evaluate_condition(step.condition):
                    logger.info(f"  Skipping step '{step.id}' (condition not met: {step.condition})")
                    skipped.add(step.id)
                    continue
                # Check required dependencies
                missing_required = [d for d in step.depends_on if d in skipped]
                if missing_required:
                    logger.info(f"  Skipping step '{step.id}' (required deps skipped: {missing_required})")
                    skipped.add(step.id)
                    continue
                runnable.append(step)

            if not runnable:
                continue

            # Execute layer in parallel
            if len(runnable) == 1:
                self._execute_step(runnable[0], context, skipped)
            else:
                with ThreadPoolExecutor(max_workers=min(len(runnable), self.max_workers)) as executor:
                    futures = {
                        executor.submit(self._execute_step, step, context, skipped): step
                        for step in runnable
                    }
                    for future in as_completed(futures):
                        step = futures[future]
                        try:
                            future.result()
                        except Exception as e:
                            logger.error(f"  Step '{step.id}' failed: {e}")
                            skipped.add(step.id)

        return context

    def _execute_step(
        self,
        step: WorkflowStep,
        context: AnalysisContext,
        skipped: set[str],
    ) -> None:
        """Execute a single workflow step."""
        handler_key = (step.role, step.skill)
        handler = self.handlers.get(handler_key)
        if not handler:
            logger.warning(f"  No handler registered for ({step.role}, {step.skill}), skipping '{step.id}'")
            skipped.add(step.id)
            return

        if self.on_progress:
            self.on_progress(step.id, f"Running {step.role}.{step.skill}...")

        # Resolve inputs from context artifacts
        resolved_inputs = self._resolve_inputs(step, context)

        logger.info(f"  Executing step '{step.id}' ({step.role}.{step.skill})...")
        result = handler(context, resolved_inputs)

        # Store result as artifact
        artifact = Artifact(
            id=step.id,
            type=f"{step.role}.{step.skill}",
            data=result,
            produced_by=step.id,
            timestamp=datetime.now(),
        )
        context.add_artifact(step.id, artifact)

        if self.on_progress:
            self.on_progress(step.id, f"Completed {step.role}.{step.skill}")

    def _resolve_inputs(self, step: WorkflowStep, context: AnalysisContext) -> dict[str, Any]:
        """Resolve step inputs from context artifacts or workflow variables."""
        resolved = {}
        for param_name, source in step.inputs.items():
            if source.startswith("variable:"):
                var_name = source[len("variable:"):]
                resolved[param_name] = getattr(context, var_name, None)
            elif source.startswith("step:"):
                parts = source[len("step:"):].split(":", 1)
                step_id = parts[0]
                artifact = context.get_artifact(step_id)
                if artifact:
                    if len(parts) > 1:
                        # Access a specific attribute of the artifact data
                        attr_name = parts[1]
                        resolved[param_name] = getattr(artifact.data, attr_name, artifact.data)
                    else:
                        resolved[param_name] = artifact.data
                else:
                    resolved[param_name] = None
            else:
                resolved[param_name] = source
        return resolved

    def _resolve_execution_order(self) -> list[list[WorkflowStep]]:
        """Topological sort into parallel execution layers."""
        steps_by_id = {s.id: s for s in self.workflow.steps}
        all_deps = {
            s.id: set(s.depends_on) | set(s.optional_depends)
            for s in self.workflow.steps
        }

        layers: list[list[WorkflowStep]] = []
        resolved: set[str] = set()
        remaining = set(steps_by_id.keys())

        while remaining:
            # Find steps whose dependencies are all resolved
            layer_ids = {
                sid for sid in remaining
                if all_deps[sid].issubset(resolved)
            }
            if not layer_ids:
                unresolved = {sid: all_deps[sid] - resolved for sid in remaining}
                logger.error(f"Circular dependency detected: {unresolved}")
                break

            layer = [steps_by_id[sid] for sid in sorted(layer_ids)]
            layers.append(layer)
            resolved |= layer_ids
            remaining -= layer_ids

        return layers

    def _evaluate_condition(self, condition: str) -> bool:
        """Evaluate a condition string against config.

        Supports dot-notation config paths like 'config.debate.enabled'.
        """
        if not condition:
            return True

        # Navigate config with dot notation
        if condition.startswith("config."):
            path = condition[len("config."):].split(".")
            value = self.config
            for key in path:
                if isinstance(value, dict):
                    value = value.get(key)
                else:
                    return False
                if value is None:
                    return False
            return bool(value)

        return True
