"""Async Slack adapter with Web API, Incoming Webhook, and HMAC signature verification."""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

import httpx

from harness.gateway.base import IncomingMessage, OutboundMessage, PlatformAdapter


def verify_slack_signature(
    signing_secret: str,
    timestamp: str,
    body: bytes,
    signature: str,
) -> bool:
    """Verify Slack `X-Slack-Signature` (`v0=...`) using HMAC-SHA256."""
    if not signing_secret or not timestamp or not signature:
        return False
    basestring = f"v0:{timestamp}:".encode("utf-8") + body
    expected = "v0=" + hmac.new(signing_secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


class SlackAdapter(PlatformAdapter):
    """Slack adapter supporting Bot Web API and Incoming Webhooks."""

    name = "slack"

    def __init__(
        self,
        *,
        bot_token: str = "",
        webhook_url: str = "",
        signing_secret: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.bot_token = bot_token
        self.webhook_url = webhook_url
        self.signing_secret = signing_secret
        self._http = http_client

    async def _client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._http is not None:
            return self._http, False
        return httpx.AsyncClient(timeout=30.0), True

    async def health_check(self) -> dict[str, Any]:
        if not self.bot_token:
            return {"platform": self.name, "ok": bool(self.webhook_url), "mode": "webhook"}
        http, owns = await self._client()
        try:
            resp = await http.post(
                "https://slack.com/api/auth.test",
                headers={"Authorization": f"Bearer {self.bot_token}"},
            )
            data = resp.json()
            return {"platform": self.name, "ok": bool(data.get("ok")), "team": data.get("team")}
        finally:
            if owns:
                await http.aclose()

    def parse_event(self, payload: dict[str, Any]) -> IncomingMessage | None:
        ev = payload.get("event") or {}
        if ev.get("type") != "message" or ev.get("bot_id"):
            return None
        txt = str(ev.get("text") or "").strip()
        ch = str(ev.get("channel") or "").strip()
        if not txt or not ch:
            return None
        return IncomingMessage(
            platform=self.name,
            chat_id=ch,
            user_id=str(ev.get("user") or ""),
            text=txt,
            message_id=str(ev.get("ts") or ""),
        )

    async def send_message(self, message: OutboundMessage) -> dict[str, Any]:
        http, owns = await self._client()
        try:
            if self.bot_token:
                resp = await http.post(
                    "https://slack.com/api/chat.postMessage",
                    headers={"Authorization": f"Bearer {self.bot_token}"},
                    json={"channel": message.chat_id, "text": message.text},
                )
                return resp.json()
            if self.webhook_url:
                resp = await http.post(self.webhook_url, json={"text": message.text})
                return {"ok": resp.status_code < 400, "status_code": resp.status_code}
            return {"ok": False, "error": "Missing SLACK_BOT_TOKEN or SLACK_WEBHOOK_URL"}
        finally:
            if owns:
                await http.aclose()
