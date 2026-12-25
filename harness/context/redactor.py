"""Outbound Secret Redaction Firewall.

Registered secrets (API keys, tokens) are scrubbed from any text, tool output,
prompt payload, memory entry, or crash trace before leaving the host or hitting disk.
"""

from __future__ import annotations

import re
from typing import Any

# Common high-signal token prefixes scrubbed defensively even if unregistered.
_GENERIC_SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{32,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{24,}"),
]

REDACTED_PLACEHOLDER = "[REDACTED_SECRET]"


class SecretRedactor:
    """Thread-safe-enough in-process secret registry and scrubber."""

    def __init__(self) -> None:
        self._secrets: set[str] = set()

    def register(self, secret: str | None) -> None:
        """Register a raw secret string to redact everywhere."""
        if not secret:
            return
        cleaned = secret.strip()
        if len(cleaned) >= 8:
            self._secrets.add(cleaned)

    def clear(self) -> None:
        self._secrets.clear()

    @property
    def registered_count(self) -> int:
        return len(self._secrets)

    def redact_text(self, text: str) -> str:
        """Scrub all registered secrets and generic API-key patterns from text."""
        if not text:
            return text
        result = text
        # Sort longest-first so substrings never leave partial fragments behind.
        for secret in sorted(self._secrets, key=len, reverse=True):
            if secret in result:
                result = result.replace(secret, REDACTED_PLACEHOLDER)
        for pattern in _GENERIC_SECRET_PATTERNS:
            result = pattern.sub(REDACTED_PLACEHOLDER, result)
        return result

    def redact_obj(self, obj: Any) -> Any:
        """Recursively scrub secrets inside nested dicts, lists, tuples, and strings."""
        if isinstance(obj, str):
            return self.redact_text(obj)
        if isinstance(obj, dict):
            return {k: self.redact_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.redact_obj(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(self.redact_obj(item) for item in obj)
        return obj

    def contains_secret(self, text: str) -> bool:
        """Return True if any registered secret appears verbatim in text."""
        if not text:
            return False
        return any(secret in text for secret in self._secrets)


# Shared process-wide redactor used by env loader, tools, context, and knowledge.
DEFAULT_REDACTOR = SecretRedactor()
