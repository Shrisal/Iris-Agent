"""Async Discord REST & Webhook adapter."""

from __future__ import annotations

from typing import Any

import httpx

from harness.gateway.base import IncomingMessage, OutboundMessage, PlatformAdapter

_API_BASE = "https://discord.com/api/v10"


class DiscordAdapter(PlatformAdapter):
    """Discord adapter supporting Bot REST API and Incoming Webhooks."""

    name = "discord"

    def __init__(
        self,
        *,
        bot_token: str = "",
        webhook_url: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.bot_token = bot_token
        self.webhook_url = webhook_url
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
            resp = await http.get(
                f"{_API_BASE}/users/@me",
                headers={"Authorization": f"Bot {self.bot_token}"},
            )
            return {"platform": self.name, "ok": resp.status_code == 200, "user": resp.json() if resp.status_code == 200 else {}}
        finally:
            if owns:
                await http.aclose()

    async def fetch_messages(self, channel_id: str, limit: int = 10) -> list[IncomingMessage]:
        if not self.bot_token:
            return []
        http, owns = await self._client()
        try:
            resp = await http.get(
                f"{_API_BASE}/channels/{channel_id}/messages",
                headers={"Authorization": f"Bot {self.bot_token}"},
                params={"limit": limit},
            )
            if resp.status_code != 200:
                return []
            out: list[IncomingMessage] = []
            for item in resp.json():
                author = item.get("author") or {}
                if author.get("bot"):
                    continue
                txt = str(item.get("content") or "").strip()
                if not txt:
                    continue
                out.append(
                    IncomingMessage(
                        platform=self.name,
                        chat_id=str(channel_id),
                        user_id=str(author.get("id", "")),
                        text=txt,
                        message_id=str(item.get("id", "")),
                    )
                )
            return out
        finally:
            if owns:
                await http.aclose()

    async def send_message(self, message: OutboundMessage) -> dict[str, Any]:
        http, owns = await self._client()
        try:
            if self.bot_token:
                resp = await http.post(
                    f"{_API_BASE}/channels/{message.chat_id}/messages",
                    headers={"Authorization": f"Bot {self.bot_token}"},
                    json={"content": message.text[:2000]},
                )
                return {"ok": resp.status_code < 400, "status_code": resp.status_code, "data": resp.json() if resp.content else {}}
            if self.webhook_url:
                resp = await http.post(self.webhook_url, json={"content": message.text[:2000]})
                return {"ok": resp.status_code < 400, "status_code": resp.status_code}
            return {"ok": False, "error": "Missing DISCORD_BOT_TOKEN or DISCORD_WEBHOOK_URL"}
        finally:
            if owns:
                await http.aclose()
