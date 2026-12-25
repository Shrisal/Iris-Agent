"""Pluggable isolation backends: Docker, WSL2, SSH (scrubbed env), Modal & E2B specs."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def is_docker_available() -> bool:
    return shutil.which("docker") is not None


def is_wsl2_available() -> bool:
    return shutil.which("wsl") is not None or shutil.which("wsl.exe") is not None


def build_docker_command(
    workspace_dir: Path,
    command: str,
    *,
    image: str = "python:3.12-slim",
    network: str = "none",
) -> list[str]:
    """Build a hardened rootless Docker command mounting only `workspace_dir` at `/workspace`."""
    ws = str(Path(workspace_dir).resolve())
    return [
        "docker",
        "run",
        "--rm",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--network={network}",
        "-v",
        f"{ws}:/workspace",
        "-w",
        "/workspace",
        image,
        "sh",
        "-c",
        command,
    ]


def build_wsl2_command(workspace_dir: Path, command: str) -> list[str]:
    """Wrap a command for execution inside WSL2."""
    ws = str(Path(workspace_dir).resolve())
    return ["wsl", "--cd", ws, "--", "sh", "-c", command]


def parse_ssh_target(uri: str) -> dict[str, Any]:
    """Parse `ssh://user@host[:port]/remote/path` or `ssh://user@host:/remote/path`."""
    raw = (uri or "").strip()
    if raw.startswith("ssh://"):
        body = raw[len("ssh://") :]
        # Support scp-style ssh://user@host:/path
        if ":/" in body and not body.split(":/", 1)[1][:1].isdigit():
            host_part, remote_path = body.split(":", 1)
            parsed = urlparse(f"ssh://{host_part}")
            return {
                "user": parsed.username or "",
                "host": parsed.hostname or host_part,
                "port": parsed.port or 22,
                "remote_path": remote_path or "~",
            }
        parsed = urlparse(raw)
        return {
            "user": parsed.username or "",
            "host": parsed.hostname or "",
            "port": parsed.port or 22,
            "remote_path": parsed.path or "~",
        }
    return {"user": "", "host": raw, "port": 22, "remote_path": "~"}


def build_ssh_command(target_uri: str, command: str) -> list[str]:
    """Build a scrubbed SSH command (never forwards local LLM API keys via SendEnv)."""
    info = parse_ssh_target(target_uri)
    dest = f"{info['user']}@{info['host']}" if info["user"] else info["host"]
    remote_cmd = f"cd {info['remote_path']} && {command}"
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
    if info["port"] and info["port"] != 22:
        cmd.extend(["-p", str(info["port"])])
    cmd.extend([dest, remote_cmd])
    return cmd


def build_modal_spec(workspace_dir: Path, command: str, *, image: str = "python:3.12-slim") -> dict[str, Any]:
    """Return ephemeral Modal microVM execution specification (`[cloud-sandbox]` extra)."""
    return {
        "backend": "modal",
        "image": image,
        "workspace_dir": str(Path(workspace_dir).resolve()),
        "command": command,
        "env_forwarded": False,
        "install_hint": 'pip install "iris-agent[cloud-sandbox]"',
    }


def build_e2b_spec(workspace_dir: Path, command: str, *, template: str = "base") -> dict[str, Any]:
    """Return ephemeral E2B sandbox execution specification (`[cloud-sandbox]` extra)."""
    return {
        "backend": "e2b",
        "template": template,
        "workspace_dir": str(Path(workspace_dir).resolve()),
        "command": command,
        "env_forwarded": False,
        "install_hint": 'pip install "iris-agent[cloud-sandbox]"',
    }
