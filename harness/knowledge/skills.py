"""Layer 3: Graduating Skills (`SKILL.md` lazy loader + Compiled Script Tool graduation)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.knowledge.store import KnowledgeStore
from harness.tools.compiled import CompiledTool

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _slug(name: str) -> str:
    return _SLUG_RE.sub("_", name.strip().lower()).strip("_") or "skill"


@dataclass
class SkillInfo:
    """Lightweight metadata entry for a `SKILL.md` playbook."""

    name: str
    description: str
    path: Path
    triggers: list[str]
    graduated_tool: str | None = None

    def one_line_index(self) -> str:
        grad = f" [compiled:{self.graduated_tool}]" if self.graduated_tool else ""
        return f"- {self.name}: {self.description}{grad}"


class SkillManager:
    """Manages Hermes-compatible `SKILL.md` playbooks and graduates them to script tools."""

    def __init__(
        self,
        skills_dir: Path,
        compiled_tools_dir: Path,
        store: KnowledgeStore | None = None,
    ) -> None:
        self.skills_dir = Path(skills_dir)
        self.compiled_tools_dir = Path(compiled_tools_dir)
        self.store = store
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.compiled_tools_dir.mkdir(parents=True, exist_ok=True)
        self._skills: dict[str, SkillInfo] = {}

    def save_skill(
        self,
        *,
        name: str,
        description: str,
        body: str,
        triggers: list[str] | None = None,
    ) -> SkillInfo:
        """Create/update a `SKILL.md` playbook file and index its 1-line metadata."""
        slug = _slug(name)
        skill_dir = self.skills_dir / slug
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_path = skill_dir / "SKILL.md"
        trig_list = triggers or []
        content = (
            "---\n"
            f"name: {slug}\n"
            f"description: {description}\n"
            f"triggers: {', '.join(trig_list)}\n"
            "---\n\n"
            f"{body.strip()}\n"
        )
        skill_path.write_text(content, encoding="utf-8")
        info = SkillInfo(name=slug, description=description, path=skill_path, triggers=trig_list)
        self._skills[slug] = info
        if self.store is not None:
            self.store.upsert(
                record_id=f"skill:{slug}",
                kind="skill",
                scope="global",
                title=slug,
                content=description,
                trigger=" ".join([slug] + trig_list),
                confidence=0.9,
            )
        return info

    def discover(self) -> list[SkillInfo]:
        """Scan skills_dir for `SKILL.md` files (loads ONLY frontmatter, never full bodies)."""
        self._skills.clear()
        if not self.skills_dir.is_dir():
            return []
        for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
            meta = _parse_frontmatter(skill_md.read_text(encoding="utf-8", errors="replace"))
            name = _slug(meta.get("name") or skill_md.parent.name)
            desc = meta.get("description") or "No description."
            triggers = [t.strip() for t in meta.get("triggers", "").split(",") if t.strip()]
            grad_manifest = self.compiled_tools_dir / f"{name}.json"
            info = SkillInfo(
                name=name,
                description=desc,
                path=skill_md,
                triggers=triggers,
                graduated_tool=name if grad_manifest.is_file() else None,
            )
            self._skills[name] = info
        return list(self._skills.values())

    def get_index_text(self) -> str:
        """Tiny 1-line-per-skill index for zero-bloat discovery."""
        if not self._skills:
            self.discover()
        if not self._skills:
            return ""
        return "\n".join(s.one_line_index() for s in self._skills.values())

    def load_body(self, name: str) -> str | None:
        """Lazily read the full `SKILL.md` body strictly on trigger."""
        slug = _slug(name)
        if slug not in self._skills:
            self.discover()
        info = self._skills.get(slug)
        if info is None or not info.path.is_file():
            return None
        return info.path.read_text(encoding="utf-8", errors="replace")

    def graduate_to_tool(
        self,
        *,
        skill_name: str,
        tool_name: str | None = None,
        description: str,
        python_script_body: str,
        parameters: dict[str, Any] | None = None,
    ) -> CompiledTool:
        """Graduate a repeatable skill into a validated local Python script tool.

        The script receives JSON arguments as `sys.argv[1]` and prints its result to stdout.
        """
        slug = _slug(tool_name or skill_name)
        # Validate Python syntax before writing!
        compile(python_script_body, f"{slug}.py", "exec")

        script_path = self.compiled_tools_dir / f"{slug}.py"
        script_path.write_text(python_script_body, encoding="utf-8")

        ct = CompiledTool(
            name=slug,
            description=description,
            script_path=script_path,
            parameters=parameters or {"type": "object", "properties": {}},
            source_skill=_slug(skill_name),
        )
        manifest_path = self.compiled_tools_dir / f"{slug}.json"
        manifest_path.write_text(json.dumps(ct.manifest_dict(), indent=2), encoding="utf-8")

        if _slug(skill_name) in self._skills:
            self._skills[_slug(skill_name)].graduated_tool = slug
        return ct


def _parse_frontmatter(text: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    if not text.startswith("---"):
        return meta
    parts = text.split("---", 2)
    if len(parts) < 3:
        return meta
    for line in parts[1].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip()
    return meta
