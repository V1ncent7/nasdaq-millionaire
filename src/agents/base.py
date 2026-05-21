import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Type

from pydantic import BaseModel

from ..data.models import AgentAnalysis, StockAnalysisBundle
from ..llm.provider import LLMProvider

if TYPE_CHECKING:
    from ..data.models import MacroData
    from ..framework.role import RoleLoader

logger = logging.getLogger(__name__)

# Module-level RoleLoader singleton
_role_loader: Optional["RoleLoader"] = None


def get_role_loader() -> "RoleLoader":
    """Get or create the singleton RoleLoader pointing to the roles/ directory."""
    global _role_loader
    if _role_loader is None:
        from ..framework.role import RoleLoader
        # Resolve roles/ dir relative to project root (3 levels up from src/agents/base.py)
        project_root = Path(__file__).resolve().parent.parent.parent
        roles_dir = project_root / "roles"
        _role_loader = RoleLoader(roles_dir)
        logger.debug(f"RoleLoader initialized: {roles_dir}")
    return _role_loader


class BaseAgent(ABC):

    def __init__(self, llm: LLMProvider, role_name: str = ""):
        self.llm = llm
        self._role_name = role_name
        self._cached_system_prompt: Optional[str] = None

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """Fallback system prompt (inline). Override or provide role_name for file-based."""
        ...

    @abstractmethod
    def prepare_context(self, bundle: StockAnalysisBundle) -> str:
        ...

    @property
    def output_model(self) -> Type[BaseModel]:
        return AgentAnalysis

    def get_system_prompt(self) -> str:
        """Get system prompt: file-based (via RoleLoader) if role_name set, else inline property."""
        if self._role_name:
            if self._cached_system_prompt is None:
                try:
                    loader = get_role_loader()
                    self._cached_system_prompt = loader.load_system_prompt(self._role_name)
                    standards = loader.load_standards(self._role_name)
                    if standards:
                        self._cached_system_prompt += "\n\n" + standards
                except FileNotFoundError:
                    logger.warning(f"Role files not found for '{self._role_name}', falling back to inline prompt")
                    self._cached_system_prompt = self.system_prompt
            return self._cached_system_prompt
        return self.system_prompt

    def analyze(self, bundle: StockAnalysisBundle) -> BaseModel:
        context = self.prepare_context(bundle)
        system = self.get_system_prompt()

        last_error = None
        for attempt in range(3):
            try:
                result = self.llm.analyze(system, context, self.output_model)
                if hasattr(result, "agent_name"):
                    result.agent_name = self.name

                # Validate and clamp
                issues = self._validate_result(result, bundle)
                if issues and attempt < 2:
                    logger.warning(f"  {self.name} attempt {attempt+1} validation issues: {issues}")
                    # Add validation feedback to context for retry
                    context += f"\n\n[VALIDATION FEEDBACK - please correct these issues]\n" + "\n".join(f"- {i}" for i in issues)
                    last_error = issues
                    continue

                # Apply post-processing clamping
                result = self._clamp_result(result)
                return result

            except Exception as e:
                logger.warning(f"  {self.name} attempt {attempt+1} failed: {e}")
                last_error = str(e)
                if attempt == 2:
                    raise

        raise RuntimeError(f"{self.name} failed after 3 attempts: {last_error}")

    def _validate_result(self, result: BaseModel, bundle: StockAnalysisBundle) -> list[str]:
        """Validate agent output for common quality problems. Returns list of issues."""
        issues = []

        if hasattr(result, 'signal') and hasattr(result, 'confidence'):
            # Check confidence is in reasonable range
            if result.confidence > 0.95:
                issues.append(f"Confidence {result.confidence} exceeds maximum 0.90 ceiling")
            if result.confidence < 0.1 and result.signal.value not in ("HOLD",):
                issues.append(f"Confidence {result.confidence} too low for non-HOLD signal {result.signal.value}")

            # Check signal-confidence alignment
            if result.signal.value in ("STRONG_BUY", "STRONG_SELL") and result.confidence < 0.5:
                issues.append(f"STRONG signal with low confidence {result.confidence} — contradictory")

        if hasattr(result, 'reasoning') and result.reasoning:
            # Check for hallucination indicators
            if len(result.reasoning) < 20:
                issues.append("Reasoning too short — likely incomplete analysis")
            # Check reasoning mentions the actual stock
            if hasattr(bundle, 'symbol') and bundle.symbol not in result.reasoning and len(result.reasoning) > 50:
                pass  # Don't flag this — LLM may use company name instead

        if hasattr(result, 'key_factors') and hasattr(result, 'key_factors'):
            if len(result.key_factors) < 2:
                issues.append(f"Only {len(result.key_factors)} key factors — need at least 3")

        # Risk-specific validation
        if hasattr(result, 'max_position_pct'):
            if result.max_position_pct > 10:
                issues.append(f"Position size {result.max_position_pct}% exceeds max 10%")
            if result.max_position_pct < 0.5:
                issues.append(f"Position size {result.max_position_pct}% unrealistically small")

        if hasattr(result, 'stop_loss_pct'):
            if result.stop_loss_pct > 25:
                issues.append(f"Stop loss {result.stop_loss_pct}% too wide")
            if result.stop_loss_pct < 1:
                issues.append(f"Stop loss {result.stop_loss_pct}% unrealistically tight")

        return issues

    def _clamp_result(self, result: BaseModel) -> BaseModel:
        """Apply hard constraints to agent output, logging when values are clamped."""
        _clamp_fields = {
            "confidence": (0.10, 0.90),
            "max_position_pct": (1.0, 10.0),
            "stop_loss_pct": (3.0, 20.0),
            "risk_reward_ratio": (0.1, 20.0),
        }
        for field_name, (lo, hi) in _clamp_fields.items():
            if not hasattr(result, field_name):
                continue
            raw = getattr(result, field_name)
            clamped = max(lo, min(hi, raw))
            if raw != clamped:
                logger.warning(
                    f"[{self.__class__.__name__}] Clamped {field_name}: "
                    f"{raw} → {clamped} (bounds [{lo}, {hi}])"
                )
            setattr(result, field_name, clamped)

        return result

    @staticmethod
    def format_macro_context(macro: "MacroData | None") -> str:
        if not macro:
            return ""
        lines = [
            "",
            "=== Macroeconomic Context ===",
            f"Fed Funds Rate: {macro.fed_funds_rate or 'N/A'}%",
            f"CPI YoY: {macro.cpi_yoy or 'N/A'}%",
            f"Unemployment: {macro.unemployment or 'N/A'}%",
            f"GDP Growth: {macro.gdp_growth or 'N/A'}%",
            f"10Y Treasury Yield: {macro.ten_year_yield or 'N/A'}%",
            f"VIX: {macro.vix or 'N/A'}",
        ]
        return "\n".join(lines)

    @staticmethod
    def format_context_anchors(bundle: StockAnalysisBundle) -> str:
        """Format the CONTEXT ANCHORS block prepended to every agent prompt.

        Purpose: anchor the LLM to:
          1. Today's date → prevents training-cutoff hallucination on catalyst timing
          2. Position state → entry/hold/trim advice instead of blanket DCA templates
          3. Portfolio NAV → correct dollar-risk math without hardcoded `$10,000`

        The pipeline attaches `_position_context` and `_portfolio_nav` to bundles.
        When either is missing we gracefully degrade (NEW_ENTRY, generic NAV).
        """
        from datetime import datetime, timezone

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        position_context = getattr(bundle, "_position_context", None)
        portfolio_nav = getattr(bundle, "_portfolio_nav", None)

        lines = [
            "=== CONTEXT ANCHORS (authoritative — do NOT infer from training data) ===",
            f"Today: {today} (UTC)",
        ]

        if position_context is not None:
            state = getattr(position_context, "state", "NEW_ENTRY")
            tier = getattr(position_context, "tier", None) or "n/a"
            shares = getattr(position_context, "shares", None)
            avg_cost = getattr(position_context, "avg_cost", None)
            cost_dd = getattr(position_context, "cost_dd", None)
            pct_nav = getattr(position_context, "current_pct_of_nav", None)

            parts = [f"state={state}", f"tier={tier}"]
            if shares is not None:
                parts.append(f"shares={shares:g}")
            if avg_cost is not None:
                parts.append(f"avg_cost=${avg_cost:.2f}")
            if cost_dd is not None:
                parts.append(f"cost_dd={cost_dd * 100:+.2f}%")
            if pct_nav is not None:
                parts.append(f"pct_of_nav={pct_nav * 100:.1f}%")
            lines.append("Position: " + " | ".join(parts))
        else:
            lines.append("Position: state=NEW_ENTRY | tier=n/a (fresh candidate — no existing holdings)")

        if portfolio_nav:
            lines.append(f"Portfolio NAV: ${portfolio_nav:,.0f}")
        lines.append("")  # blank line terminator
        return "\n".join(lines)
