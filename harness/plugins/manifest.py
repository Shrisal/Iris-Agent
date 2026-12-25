"""Plugin manifest (`iris-plugin.toml`) parser and SHA-256 content hasher."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PluginManifest:
    """Capability-declared, commit-pinnable plugin manifest."""

    name: str
    version: str = "1.0.0"
    category: str = "developer"
    description: str = ""
    commit_sha: str = ""
    sha256: str = ""
    env_allowlist: list[str] = field(default_factory=list)
    allowed_domains: list[str] = field(default_factory=list)
    fs_scope: str = "workspace"
    tools: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_dir_sha256(plugin_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over all files in `plugin_dir`."""
    root = Path(plugin_dir).resolve()
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def load_plugin_manifest(plugin_dir: Path) -> PluginManifest:
    """Load `iris-plugin.toml` from `plugin_dir` and compute its content digest."""
    root = Path(plugin_dir).resolve()
    toml_path = root / "iris-plugin.toml"
    if not toml_path.is_file():
        raise FileNotFoundError(f"Missing iris-plugin.toml in {root}")
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    meta = data.get("plugin") if isinstance(data.get("plugin"), dict) else data
    perms = data.get("permissions") if isinstance(data.get("permissions"), dict) else {}
    tools = data.get("tools") if isinstance(data.get("tools"), list) else []
    name = str(meta.get("name") or root.name).strip()
    return PluginManifest(
        name=name,
        version=str(meta.get("version") or "1.0.0"),
        category=str(meta.get("category") or "developer"),
        description=str(meta.get("description") or ""),
        commit_sha=str(meta.get("commit_sha") or ""),
        sha256=compute_dir_sha256(root),
        env_allowlist=[str(x) for x in (perms.get("env_allowlist") or [])],
        allowed_domains=[str(x) for x in (perms.get("allowed_domains") or [])],
        fs_scope=str(perms.get("fs_scope") or "workspace"),
        tools=[t for t in tools if isinstance(t, dict)],
    )
