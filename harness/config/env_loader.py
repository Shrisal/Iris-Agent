"""Minimal .env loader with automatic secret registration.

Searches `.env`, `ENVs/.env.txt`, and `ENVs/.env` relative to the workspace,
plus process environment variables, looking for `API_KEY` or `OPENROUTER_API_KEY`.
Secret values are registered in `SecretRedactor` and never logged.
"""

from __future__ import annotations

import os
from pathlib import Path

from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor

_CANDIDATE_REL_PATHS = (
    ".env",
    "ENVs/.env.txt",
    "ENVs/.env",
    ".env.txt",
)

_KEY_NAMES = ("OPENROUTER_API_KEY", "API_KEY")


def discover_env_files(workspace_dir: Path | None = None) -> list[Path]:
    """Return existing env candidate files under workspace_dir in priority order."""
    base = (workspace_dir or Path.cwd()).resolve()
    found: list[Path] = []
    for rel in _CANDIDATE_REL_PATHS:
        candidate = base / rel
        if candidate.is_file():
            found.append(candidate)
    return found


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from an env file without executing shell syntax."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def load_api_key(
    workspace_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
    env_names: tuple[str, ...] = _KEY_NAMES,
) -> tuple[str | None, str | None]:
    """Load OpenRouter API key and register it with the SecretRedactor.

    Returns `(api_key, source_label)` without exposing the key value in source_label.
    """
    active_redactor = redactor or DEFAULT_REDACTOR

    # 1. Process environment first
    for name in env_names:
        val = os.environ.get(name, "").strip()
        if val:
            active_redactor.register(val)
            return val, f"env:{name}"

    # 2. Local env files
    for env_path in discover_env_files(workspace_dir):
        parsed = parse_env_file(env_path)
        for name in env_names:
            val = parsed.get(name, "").strip()
            if val:
                active_redactor.register(val)
                # Register any other secret-looking keys in the same file too.
                for k, v in parsed.items():
                    if v and any(tok in k.upper() for tok in ("KEY", "TOKEN", "SECRET", "PASS")):
                        active_redactor.register(v)
                return val, f"file:{env_path.name}:{name}"

    return None, None
