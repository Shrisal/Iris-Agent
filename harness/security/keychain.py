"""OS Keychain credential store (`iris auth set`) with `0600` `.env` fallback."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from harness.config.env_loader import save_env_secret
from harness.context.redactor import DEFAULT_REDACTOR


class KeychainStore:
    """Stores provider secrets in native OS Keychain (optional `keyring`) or `~/.iris/.env`."""

    SERVICE_NAME = "iris-agent"

    def __init__(self, env_path: Path) -> None:
        self.env_path = Path(env_path)
        self.has_keyring = importlib.util.find_spec("keyring") is not None

    def set_secret(self, name: str, value: str) -> dict[str, Any]:
        DEFAULT_REDACTOR.register(value)
        if self.has_keyring:
            import keyring  # type: ignore[import-not-found]

            keyring.set_password(self.SERVICE_NAME, name, value)
            return {"stored_in": "os_keychain", "name": name}
        save_env_secret(name, value, self.env_path)
        return {"stored_in": str(self.env_path), "name": name}

    def get_secret(self, name: str) -> str | None:
        if self.has_keyring:
            import keyring  # type: ignore[import-not-found]

            val = keyring.get_password(self.SERVICE_NAME, name)
            if val:
                DEFAULT_REDACTOR.register(val)
                return str(val)
        return None
