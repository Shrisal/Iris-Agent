"""Async Telegram Bot API adapter using httpx."""

from __future__ import annotations

from typing import Any

import httpx

from harness.gateway.base import IncomingMessage, OutboundMessage, PlatformAdapter

_MAX_TG_LEN = 4000


def _chunk_text(text: str, limit: int = _MAX_TG_LEN) -> list[str]:
    if len(text) <= limit:
        return [text]
    return [text[i : i + limit] for i in range(0, len(text), limit)]


class TelegramAdapter(PlatformAdapter):
    """Minimal Telegram Bot API adapter supporting long-polling and chunked replies."""

    name = "telegram"

    def __init__(self, bot_token: str, http_client: httpx.AsyncClient | None = None) -> None:
        self.bot_token = bot_token
        self._base = f"https://api.telegram.org/bot{bot_token}"
        self._http = http_client
        self._offset = 0

    async def _client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._http is not None:
            return self._http, False
        return httpx.AsyncClient(timeout=30.0), True

    async def health_check(self) -> dict[str, Any]:
        http, owns = await self._client()
        try:
            resp = await http.get(f"{self._base}/getMe")
            data = resp.json()
            return {"platform": self.name, "ok": bool(data.get("ok")), "bot": data.get("result", {})}
        finally:
            if owns:
                await http.aclose()

    async def poll(self) -> list[IncomingMessage]:
        http, owns = await self._client()
        try:
            resp = await http.get(f"{self._base}/getUpdates", params={"offset": self._offset, "timeout": 1})
            data = resp.json()
            msgs: list[IncomingMessage] = []
            for upd in data.get("result", []) or []:
                uid = int(upd.get("update_id", 0))
                if uid >= self._offset:
                    self._offset = uid + 1
                msg = upd.get("message") or {}
                txt = str(msg.get("text") or "").strip()
                chat = msg.get("chat") or {}
                frm = msg.get("from") or {}
                if not txt or "id" not in chat:
                    continue
                msgs.append(
                    IncomingMessage(
                        platform=self.name,
                        chat_id=str(chat["id"]),
                        user_id=str(frm.get("id", "")),
                        text=txt,
                        message_id=str(msg.get("message_id", "")),
                    )
                )
            return msgs
        finally:
            if owns:
                await http.aclose()

    async def send_chat_action(self, chat_id: str, action: str = "typing") -> None:
        http, owns = await self._client()
        try:
            await http.post(f"{self._base}/sendChatAction", json={"chat_id": chat_id, "action": action})
        finally:
            if owns:
                await http.aclose()

    async def send_message(self, message: OutboundMessage) -> dict[str, Any]:
        http, owns = await self._client()
        try:
            last_resp: dict[str, Any] = {"ok": False}
            for chunk in _chunk_text(message.text):
                payload: dict[str, Any] = {"chat_id": message.chat_id, "text": chunk}
                if message.reply_to_message_id:
                    payload["reply_to_message_id"] = message.reply_to_message_id
                resp = await http.post(f"{self._base}/sendMessage", json=payload)
                last_resp = resp.json()
            return last_resp
        finally:
            if owns:
                await http.aclose()
