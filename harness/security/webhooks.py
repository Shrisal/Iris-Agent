"""Webhook signature verification & DM pairing security for messaging gateways."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any


def verify_slack_signature(
    signing_secret: str,
    timestamp: str,
    body: bytes | str,
    signature: str,
    *,
    now: float | None = None,
    max_skew_sec: int = 300,
) -> bool:
    """Verify Slack `X-Slack-Signature` (HMAC-SHA256 `v0=...`) with replay-window check."""
    if not signing_secret or not timestamp or not signature:
        return False
    try:
        ts_val = int(timestamp)
    except ValueError:
        return False
    cur = time.time() if now is None else now
    if abs(cur - ts_val) > max_skew_sec:
        return False
    raw = body.encode("utf-8") if isinstance(body, str) else body
    basestring = f"v0:{timestamp}:".encode("utf-8") + raw
    expected = "v0=" + hmac.new(signing_secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature.strip())


def verify_whatsapp_signature(app_secret: str, body: bytes | str, signature: str) -> bool:
    """Verify Meta/WhatsApp `X-Hub-Signature-256` (`sha256=...`)."""
    if not app_secret or not signature:
        return False
    raw = body.encode("utf-8") if isinstance(body, str) else body
    expected = "sha256=" + hmac.new(app_secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature.strip())


def verify_telegram_secret_token(expected_token: str, header_token: str) -> bool:
    """Constant-time verification for Telegram `X-Telegram-Bot-Api-Secret-Token`."""
    if not expected_token or not header_token:
        return False
    return hmac.compare_digest(expected_token.strip(), header_token.strip())


class DMPairingStore:
    """Manages 6-digit DM pairing codes and approved `(platform, user_id)` pairs."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"pending": {}, "approved": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("pending", {})
                data.setdefault("approved", [])
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {"pending": {}, "approved": []}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent), prefix=".pair_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(data, indent=2) + "\n")
            os.replace(tmp_name, self.path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass

    def issue_code(self, platform: str, user_id: str, *, ttl_sec: int = 600) -> str:
        code = f"{secrets.randbelow(900000) + 100000:06d}"
        data = self._load()
        data["pending"][code] = {
            "platform": platform.lower(),
            "user_id": str(user_id),
            "expires_at": time.time() + ttl_sec,
        }
        self._save(data)
        return code

    def approve_code(self, code: str) -> dict[str, str] | None:
        data = self._load()
        entry = data["pending"].pop(code.strip(), None)
        if not entry or float(entry.get("expires_at", 0)) < time.time():
            self._save(data)
            return None
        pair = f"{entry['platform']}:{entry['user_id']}"
        if pair not in data["approved"]:
            data["approved"].append(pair)
        self._save(data)
        return {"platform": entry["platform"], "user_id": entry["user_id"]}

    def is_approved(self, platform: str, user_id: str) -> bool:
        data = self._load()
        return f"{platform.lower()}:{user_id}" in data.get("approved", [])
