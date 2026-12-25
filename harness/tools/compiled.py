"""Compiled local script tools (Layer 3 Stage B — prose playbook graduated to 1-call tool)."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.tools.registry import ToolRegistry, ToolSpec


@dataclass
class CompiledTool:
    """Metadata for a graduated Python script tool stored under `.harness_data/compiled_tools`."""

    name: str
    description: str
    script_path: Path
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    source_skill: str = ""

    def manifest_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "script": self.script_path.name,
            "parameters": self.parameters,
            "source_skill": self.source_skill,
        }


class CompiledToolRunner:
    """Discovers, validates, and registers graduated local script tools."""

    def __init__(self, tools_dir: Path, workspace_dir: Path) -> None:
        self.tools_dir = tools_dir
        self.workspace_dir = workspace_dir
        self.tools: dict[str, CompiledTool] = {}

    def load_all(self, registry: ToolRegistry | None = None, group: str = "compiled") -> list[CompiledTool]:
        loaded: list[CompiledTool] = []
        if not self.tools_dir.is_dir():
            return loaded
        for manifest_path in sorted(self.tools_dir.glob("*.json")):
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                script_path = self.tools_dir / data["script"]
                if not script_path.is_file():
                    continue
                ct = CompiledTool(
                    name=data["name"],
                    description=data["description"],
                    script_path=script_path,
                    parameters=data.get("parameters", {"type": "object", "properties": {}}),
                    source_skill=data.get("source_skill", ""),
                )
                self.tools[ct.name] = ct
                loaded.append(ct)
                if registry is not None:
                    self.register_one(ct, registry, group=group)
            except (OSError, KeyError, json.JSONDecodeError):
                continue
        return loaded

    def register_one(self, ct: CompiledTool, registry: ToolRegistry, group: str = "compiled") -> None:
        def _run(**kwargs: Any) -> str:
            proc = subprocess.run(
                [sys.executable, str(ct.script_path), json.dumps(kwargs)],
                cwd=str(self.workspace_dir),
                capture_output=True,
                text=True,
                timeout=60,
            )
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if proc.returncode != 0:
                return f"[compiled:{ct.name} exit={proc.returncode}]\n{out}\n{err}".strip()
            return out or f"[compiled:{ct.name} ok]"

        registry.register(
            ToolSpec(
                name=ct.name,
                description=f"[Compiled skill] {ct.description}",
                parameters=ct.parameters,
                handler=_run,
                group=group,
                read_only=False,
            )
        )
