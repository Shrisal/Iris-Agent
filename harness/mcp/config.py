"""MCP server configuration store and external importer (Claude/Cursor/VS Code/Hermes)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.config.yaml_simple import load_yaml


@dataclass
class MCPServerConfig:
    """Configuration for a single MCP server (`stdio`, `http`, or `sse`)."""

    name: str
    transport: str = "stdio"  # "stdio" | "http" | "sse"
    command: str = ""
    args: list[str] = field(default_factory=list)
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    env_allowlist: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    approval: str = "prompt"  # "allow" | "prompt" | "read-only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "transport": self.transport,
            "command": self.command,
            "args": list(self.args),
            "url": self.url,
            "headers": dict(self.headers),
            "env_allowlist": list(self.env_allowlist),
            "env": dict(self.env),
            "enabled": bool(self.enabled),
            "approval": self.approval,
        }

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> MCPServerConfig:
        transport = str(data.get("transport") or data.get("type") or "").strip().lower()
        url = str(data.get("url") or data.get("endpoint") or "").strip()
        command = str(data.get("command") or "").strip()
        if not transport:
            if url:
                transport = "sse" if "/sse" in url.lower() else "http"
            else:
                transport = "stdio"
        if transport not in ("stdio", "http", "sse"):
            transport = "http" if url else "stdio"

        raw_args = data.get("args") or []
        args = [str(a) for a in raw_args] if isinstance(raw_args, list) else [str(raw_args)]
        raw_headers = data.get("headers") or {}
        headers = {str(k): str(v) for k, v in raw_headers.items()} if isinstance(raw_headers, dict) else {}
        raw_env = data.get("env") or {}
        env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}
        raw_allow = data.get("env_allowlist") or data.get("envAllowlist") or []
        env_allowlist = [str(k) for k in raw_allow] if isinstance(raw_allow, list) else []
        approval = str(data.get("approval") or "prompt").strip().lower()
        if approval not in ("allow", "prompt", "read-only"):
            approval = "prompt"
        enabled = bool(data.get("enabled", True))
        return cls(
            name=name.strip(),
            transport=transport,
            command=command,
            args=args,
            url=url,
            headers=headers,
            env_allowlist=env_allowlist,
            env=env,
            enabled=enabled,
            approval=approval,
        )


class MCPConfigStore:
    """Atomically reads and writes `~/.iris/mcp.json`."""

    def __init__(self, iris_home: Path) -> None:
        self.iris_home = Path(iris_home)
        self.path = self.iris_home / "mcp.json"

    def load(self) -> dict[str, MCPServerConfig]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        servers_raw = raw.get("mcpServers") or raw.get("servers") or {}
        if not isinstance(servers_raw, dict):
            return {}
        out: dict[str, MCPServerConfig] = {}
        for name, cfg in servers_raw.items():
            if isinstance(cfg, dict) and str(name).strip():
                out[str(name).strip()] = MCPServerConfig.from_dict(str(name).strip(), cfg)
        return out

    def save(self, servers: dict[str, MCPServerConfig]) -> Path:
        self.iris_home.mkdir(parents=True, exist_ok=True)
        payload = {"mcpServers": {k: v.to_dict() for k, v in sorted(servers.items())}}
        text = json.dumps(payload, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=str(self.iris_home), prefix=".mcp_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp_name, self.path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
        return self.path

    def add_server(self, config: MCPServerConfig) -> Path:
        servers = self.load()
        servers[config.name] = config
        return self.save(servers)

    def remove_server(self, name: str) -> bool:
        servers = self.load()
        if name not in servers:
            return False
        del servers[name]
        self.save(servers)
        return True

    def get_server(self, name: str) -> MCPServerConfig | None:
        return self.load().get(name)


def _default_external_config_paths() -> list[tuple[str, Path]]:
    home = Path.home()
    candidates: list[tuple[str, Path]] = []
    if os.name == "nt":
        appdata = os.environ.get("APPDATA", "")
        if appdata:
            candidates.append(("claude_desktop", Path(appdata) / "Claude" / "claude_desktop_config.json"))
            candidates.append(("vscode", Path(appdata) / "Code" / "User" / "mcp.json"))
    else:
        candidates.append(
            ("claude_desktop", home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json")
        )
        candidates.append(("claude_desktop", home / ".config" / "Claude" / "claude_desktop_config.json"))
        candidates.append(("vscode", home / ".config" / "Code" / "User" / "mcp.json"))
    candidates.append(("cursor", home / ".cursor" / "mcp.json"))
    candidates.append(("hermes", home / ".hermes" / "config.yaml"))
    return candidates


def _parse_external_file(path: Path) -> dict[str, MCPServerConfig]:
    if not path.is_file():
        return {}
    suffix = path.suffix.lower()
    raw: dict[str, Any] = {}
    if suffix in (".yaml", ".yml"):
        loaded = load_yaml(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(loaded, dict):
            raw = loaded
    else:
        try:
            loaded = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict):
                raw = loaded
        except json.JSONDecodeError:
            return {}

    servers_dict = raw.get("mcpServers") or raw.get("servers") or raw.get("mcp_servers") or {}
    if not isinstance(servers_dict, dict):
        return {}
    out: dict[str, MCPServerConfig] = {}
    for name, cfg in servers_dict.items():
        if isinstance(cfg, dict) and str(name).strip():
            out[str(name).strip()] = MCPServerConfig.from_dict(str(name).strip(), cfg)
    return out


def import_external_mcp_configs(source: str | Path | None = None) -> tuple[dict[str, MCPServerConfig], list[str]]:
    """Import MCP server definitions from Claude Desktop, Cursor, VS Code, or Hermes configs.

    Returns ``(imported_servers, source_files_read)``.
    """
    imported: dict[str, MCPServerConfig] = {}
    sources_used: list[str] = []

    if source is not None and str(source).strip():
        src_path = Path(str(source).strip()).expanduser().resolve()
        parsed = _parse_external_file(src_path)
        if parsed:
            imported.update(parsed)
            sources_used.append(str(src_path))
        return imported, sources_used

    for _label, cand in _default_external_config_paths():
        parsed = _parse_external_file(cand)
        if parsed:
            for name, cfg in parsed.items():
                imported.setdefault(name, cfg)
            sources_used.append(str(cand))
    return imported, sources_used
