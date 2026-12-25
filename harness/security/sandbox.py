"""Pluggable isolation backends: rootless Docker & WSL2 command builders."""

from __future__ import annotations

import shutil
from pathlib import Path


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
