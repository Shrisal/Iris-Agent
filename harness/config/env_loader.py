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
    """Return existing env candidate files under workspace_dir and IRIS_HOME in priority order."""
    base = (workspace_dir or Path.cwd()).resolve()
    found: list[Path] = []
    for rel in _CANDIDATE_REL_PATHS:
        candidate = base / rel
        if candidate.is_file():
            found.append(candidate)
    # Also check user home (~/.iris/.env or $IRIS_HOME/.env)
    env_home = os.environ.get("IRIS_HOME", "").strip()
    iris_home = Path(env_home).expanduser().resolve() if env_home else (Path.home() / ".iris").resolve()
    home_env = iris_home / ".env"
    if home_env.is_file() and home_env not in found:
        found.append(home_env)
    return found


def save_env_secret(
    key: str,
    value: str,
    env_path: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> Path:
    """Persist or update a KEY=VALUE entry in `~/.iris/.env` and register it with SecretRedactor."""
    clean_key = key.strip()
    clean_val = value.strip()
    if not clean_key:
        raise ValueError("Environment variable name cannot be empty.")
    if env_path is None:
        env_home = os.environ.get("IRIS_HOME", "").strip()
        iris_home = Path(env_home).expanduser().resolve() if env_home else (Path.home() / ".iris").resolve()
        env_path = iris_home / ".env"
    env_path = env_path.expanduser().resolve()
    env_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    replaced = False
    if env_path.is_file():
        for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                existing_k = stripped.split("=", 1)[0].strip()
                if existing_k == clean_key:
                    lines.append(f"{clean_key}={clean_val}")
                    replaced = True
                    continue
            lines.append(raw)
    if not replaced:
        lines.append(f"{clean_key}={clean_val}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass
    active_redactor = redactor or DEFAULT_REDACTOR
    if clean_val:
        active_redactor.register(clean_val)
    return env_path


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


def load_provider_credentials(
    provider_id: str,
    workspace_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> tuple[str | None, str | None]:
    """Load API key for any registered provider (env first, then workspace/IRIS_HOME .env files)."""
    from harness.router.providers import get_provider

    pdef = get_provider(provider_id)
    if pdef is None:
        return None, None
    if not pdef.api_key_env_vars:
        return None, None
    return load_api_key(
        workspace_dir=workspace_dir,
        redactor=redactor,
        env_names=pdef.api_key_env_vars,
    )


def register_all_env_secrets(
    workspace_dir: Path | None = None,
    redactor: SecretRedactor | None = None,
) -> int:
    """Register all secret-looking keys across discovered .env files with SecretRedactor."""
    active_redactor = redactor or DEFAULT_REDACTOR
    before = active_redactor.registered_count
    for env_path in discover_env_files(workspace_dir):
        parsed = parse_env_file(env_path)
        for k, v in parsed.items():
            if v and any(tok in k.upper() for tok in ("KEY", "TOKEN", "SECRET", "PASS")):
                active_redactor.register(v)
    return active_redactor.registered_count - before
