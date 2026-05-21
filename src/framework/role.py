"""Role definitions and prompt template loading — CC_Test pattern."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class RoleSkill:
    name: str
    description: str
    prompt_template: str  # relative path within role dir, e.g. "prompts/analyze_stock.md"


@dataclass
class Role:
    name: str
    title: str
    description: str
    llm_tier: str = "quick"  # "quick" or "deep"
    output_model: str = "AgentAnalysis"
    skills: list[RoleSkill] = field(default_factory=list)
    collaborators: list[str] = field(default_factory=list)


class RoleLoader:
    """Loads role definitions and renders prompt templates from the roles/ directory."""

    def __init__(self, roles_dir: str | Path):
        self.roles_dir = Path(roles_dir)
        self._role_cache: dict[str, Role] = {}
        self._prompt_cache: dict[str, str] = {}

    def load_role(self, role_name: str) -> Role:
        if role_name in self._role_cache:
            return self._role_cache[role_name]

        role_path = self.roles_dir / role_name / "role.yaml"
        if not role_path.exists():
            raise FileNotFoundError(f"Role definition not found: {role_path}")

        with open(role_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        skills = [
            RoleSkill(
                name=s["name"],
                description=s.get("description", ""),
                prompt_template=s.get("prompt_template", f"prompts/{s['name']}.md"),
            )
            for s in data.get("skills", [])
        ]

        role = Role(
            name=data["name"],
            title=data.get("title", data["name"]),
            description=data.get("description", ""),
            llm_tier=data.get("llm_tier", "quick"),
            output_model=data.get("output_model", "AgentAnalysis"),
            skills=skills,
            collaborators=data.get("collaborators", []),
        )
        self._role_cache[role_name] = role
        return role

    def _read_file(self, path: Path) -> str:
        cache_key = str(path)
        if cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key]
        if not path.exists():
            raise FileNotFoundError(f"Prompt file not found: {path}")
        content = path.read_text(encoding="utf-8")
        self._prompt_cache[cache_key] = content
        return content

    def load_system_prompt(self, role_name: str) -> str:
        return self._read_file(self.roles_dir / role_name / "prompts" / "system.md")

    def load_standards(self, role_name: str) -> Optional[str]:
        path = self.roles_dir / role_name / "standards.md"
        if path.exists():
            return self._read_file(path)
        return None

    def load_skill_prompt(self, role_name: str, skill_name: str) -> str:
        role = self.load_role(role_name)
        for skill in role.skills:
            if skill.name == skill_name:
                return self._read_file(self.roles_dir / role_name / skill.prompt_template)
        raise ValueError(f"Skill '{skill_name}' not found in role '{role_name}'")

    def render_prompt(self, role_name: str, skill_name: str, variables: dict) -> str:
        template = self.load_skill_prompt(role_name, skill_name)
        for key, value in variables.items():
            template = template.replace("{{" + key + "}}", str(value))
        return template

    def build_full_prompt(self, role_name: str, skill_name: str, variables: dict) -> str:
        """Assemble prompt in CC_Test order: system + standards + skill template."""
        parts = [self.load_system_prompt(role_name)]

        standards = self.load_standards(role_name)
        if standards:
            parts.append(standards)

        parts.append(self.render_prompt(role_name, skill_name, variables))
        return "\n\n".join(parts)
