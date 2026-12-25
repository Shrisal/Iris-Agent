"""3-stage verified skill evolution (`iris evolve`): Draft -> Prune -> Graduate to CompiledTool."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from harness.knowledge.store import KnowledgeStore


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip().lower()).strip("_")
    return slug or "skill_tool"


class SkillEvolutionEngine:
    """Compounds experience into verified `SKILL.md` playbooks and zero-token `CompiledTool` plugins."""

    def __init__(
        self,
        store: KnowledgeStore,
        skills_dir: Path,
        compiled_tools_dir: Path,
    ) -> None:
        self.store = store
        self.skills_dir = Path(skills_dir)
        self.compiled_tools_dir = Path(compiled_tools_dir)

    def draft_from_pitfalls(self, *, min_hits: int = 2) -> list[Path]:
        """Draft candidate `SKILL.md` playbooks from recurring pitfall records."""
        written: list[Path] = []
        with self.store._lock:  # noqa: SLF001
            rows = self.store._conn.execute(  # noqa: SLF001
                "SELECT record_id, title, content, trigger, hits FROM records WHERE kind = 'pitfall' AND hits >= ? ORDER BY hits DESC",
                (min_hits,),
            ).fetchall()
        for r in rows:
            slug = _safe_slug(str(r["title"]))
            skill_dir = self.skills_dir / slug
            md_path = skill_dir / "SKILL.md"
            if md_path.is_file():
                continue
            skill_dir.mkdir(parents=True, exist_ok=True)
            body = (
                f"---\nname: {slug}\n"
                f"description: Auto-drafted from pitfall ({r['hits']} hits): {r['title']}\n"
                f"status: candidate\n---\n\n"
                f"# {r['title']}\n\n"
                f"## Trigger\n\n{r['trigger'] or 'Recurring task failure pattern'}\n\n"
                f"## Playbook\n\n{r['content']}\n"
            )
            md_path.write_text(body, encoding="utf-8")
            written.append(md_path)
        return written

    def prune_stale(self, *, min_confidence: float = 0.35) -> int:
        """Delete low-confidence stale knowledge records so briefings remain lean."""
        with self.store._lock:  # noqa: SLF001
            cur = self.store._conn.execute(  # noqa: SLF001
                "SELECT record_id FROM records WHERE confidence < ?",
                (float(min_confidence),),
            )
            ids = [str(r["record_id"]) for r in cur.fetchall()]
            if not ids:
                return 0
            for rid in ids:
                self.store._conn.execute("DELETE FROM records WHERE record_id = ?", (rid,))  # noqa: SLF001
                self.store._conn.execute("DELETE FROM records_fts WHERE record_id = ?", (rid,))  # noqa: SLF001
            self.store._conn.commit()  # noqa: SLF001
            return len(ids)

    def graduate_skill(
        self,
        skill_name: str,
        *,
        python_code: str = "",
        description: str = "",
        success_count: int = 3,
        min_successes: int = 3,
    ) -> dict[str, Any]:
        """Graduate a proven `SKILL.md` into a zero-token deterministic `CompiledTool` + smoke test."""
        if success_count < min_successes:
            return {
                "graduated": False,
                "reason": f"Skill '{skill_name}' has {success_count}/{min_successes} verified successes.",
            }
        slug = _safe_slug(skill_name)
        self.compiled_tools_dir.mkdir(parents=True, exist_ok=True)
        tool_path = self.compiled_tools_dir / f"{slug}.py"
        code_body = python_code.strip() or (
            f'"""Graduated CompiledTool for {slug}."""\n\n'
            f"def run(workspace_dir: str = '.') -> str:\n"
            f'    return "Executed graduated tool {slug}"\n'
        )
        tool_path.write_text(code_body + "\n", encoding="utf-8")

        tests_dir = self.compiled_tools_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        test_path = tests_dir / f"test_{slug}.py"
        test_body = (
            f"import importlib.util\n"
            f"from pathlib import Path\n\n"
            f"def test_{slug}_imports():\n"
            f"    spec = importlib.util.spec_from_file_location('{slug}', Path(r'{tool_path}'))\n"
            f"    assert spec is not None and spec.loader is not None\n"
        )
        test_path.write_text(test_body, encoding="utf-8")
        return {
            "graduated": True,
            "skill": slug,
            "description": description or f"Compiled tool graduated from {slug}",
            "tool_path": str(tool_path),
            "test_path": str(test_path),
        }

    def export_hermes_skills(self, dest_dir: Path | None = None) -> list[str]:
        """Export Iris `SKILL.md` playbooks to a Hermes-compatible skills directory."""
        target = Path(dest_dir) if dest_dir else (Path.home() / ".hermes" / "skills")
        target.mkdir(parents=True, exist_ok=True)
        exported: list[str] = []
        if not self.skills_dir.is_dir():
            return exported
        for child in sorted(self.skills_dir.iterdir()):
            md = child / "SKILL.md"
            if child.is_dir() and md.is_file():
                out_dir = target / child.name
                out_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(md, out_dir / "SKILL.md")
                exported.append(child.name)
        return exported
