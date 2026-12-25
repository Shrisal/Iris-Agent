"""Dependency-free local asyncio HTTP webhook server for the Iris Agent gateway."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from harness.gateway.base import IncomingMessage
from harness.gateway.router import GatewayRouter


class WebhookGatewayServer:
    """Lightweight HTTP/1.1 JSON server supporting /health, /v1/message, and /hooks/<platform>."""

    def __init__(
        self,
        router: GatewayRouter,
        *,
        host: str = "127.0.0.1",
        port: int = 8787,
        auth_token: str = "",
    ) -> None:
        self.router = router
        self.host = host
        self.port = port
        self.auth_token = auth_token.strip()
        self._server: asyncio.AbstractServer | None = None
        self.bound_port: int = port

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        sockets = self._server.sockets or []
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])
        return self.bound_port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]) -> None:
        reason = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found", 500: "Internal Server Error"}.get(status, "OK")
        raw = json.dumps(payload).encode("utf-8")
        headers = (
            f"HTTP/1.1 {status} {reason}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(headers + raw)
        await writer.drain()
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = (await reader.readline()).decode("ascii", errors="replace").strip()
            if not req_line:
                writer.close()
                return
            parts = req_line.split()
            if len(parts) < 2:
                await self._send_json(writer, 400, {"error": "Malformed request line"})
                return
            method, path = parts[0].upper(), parts[1].split("?", 1)[0]

            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if not line or line in (b"\r\n", b"\n"):
                    break
                decoded = line.decode("ascii", errors="replace").strip()
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length") or 0)
            body = await reader.readexactly(content_len) if content_len > 0 else b""

            if method == "GET" and path == "/health":
                await self._send_json(
                    writer,
                    200,
                    {"ok": True, "sessions": self.router.active_session_count},
                )
                return

            if self.auth_token:
                auth = headers.get("authorization", "")
                if auth != f"Bearer {self.auth_token}":
                    await self._send_json(writer, 401, {"error": "Unauthorized"})
                    return

            if method != "POST":
                await self._send_json(writer, 404, {"error": "Not found"})
                return

            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except ValueError:
                await self._send_json(writer, 400, {"error": "Invalid JSON body"})
                return

            if path == "/v1/message":
                msg = IncomingMessage(
                    platform=str(data.get("platform") or "webhook"),
                    chat_id=str(data.get("chat_id") or "default"),
                    user_id=str(data.get("user_id") or "anonymous"),
                    text=str(data.get("text") or ""),
                )
            elif path.startswith("/hooks/"):
                plat = path.split("/", 2)[2].lower()
                if plat == "slack" and "challenge" in data:
                    await self._send_json(writer, 200, {"challenge": data["challenge"]})
                    return
                msg = IncomingMessage(
                    platform=plat,
                    chat_id=str(data.get("chat_id") or data.get("channel") or "default"),
                    user_id=str(data.get("user_id") or data.get("user") or "anonymous"),
                    text=str(data.get("text") or ""),
                )
            else:
                await self._send_json(writer, 404, {"error": "Not found"})
                return

            out = await self.router.handle_message(msg)
            await self._send_json(
                writer,
                200,
                {
                    "ok": True,
                    "platform": out.platform,
                    "chat_id": out.chat_id,
                    "reply": out.text,
                },
            )
        except Exception as exc:  # noqa: BLE001
            await self._send_json(writer, 500, {"error": str(exc)})
