"""Pure-Python JSON-RPC 2.0 Agent Client Protocol (ACP) server wrapping HarnessApp."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from harness import __version__
from harness.cli.app import HarnessApp
from harness.context.xray import build_workspace_xray

ACP_PROTOCOL_VERSION = "2025-03-01"
IRIS_ACP_EXTENSIONS = ("iris/xray", "iris/undo", "iris/budget", "iris/model")


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class ACPServer:
    """Speaks ACP JSON-RPC 2.0 over stdio or HTTP with Iris-exclusive IDE extensions."""

    def __init__(self, app: HarnessApp) -> None:
        self.app = app
        self._cancelled = False
        self._notify_fn: Any | None = None

    def _emit_notification(self, method: str, params: dict[str, Any]) -> None:
        if self._notify_fn is not None:
            self._notify_fn({"jsonrpc": "2.0", "method": method, "params": params})

    async def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request dict and return its response (or None for notifications)."""
        if not isinstance(req, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request")
        req_id = req.get("id")
        method = str(req.get("method") or "")
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        if not method:
            return _jsonrpc_error(req_id, -32600, "Missing method")

        # Notifications have no id
        is_notification = "id" not in req

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": ACP_PROTOCOL_VERSION,
                    "agentInfo": {
                        "name": "iris-agent",
                        "version": __version__,
                    },
                    "agentCapabilities": {
                        "streaming": True,
                        "sessionResume": True,
                        "irisExtensions": list(IRIS_ACP_EXTENSIONS),
                    },
                }
                return None if is_notification else _jsonrpc_result(req_id, result)

            if method in ("notifications/initialized", "initialized"):
                return None

            if method == "session/new":
                self.app.session.clear() if hasattr(self.app.session, "clear") else None
                self.app.session_id = self.app._new_session_id()  # noqa: SLF001
                self._cancelled = False
                result = {
                    "sessionId": self.app.session_id,
                    "workspace": str(self.app.config.workspace_dir),
                    "provider": self.app.config.active_provider,
                    "model": self.app.config.preferred_model_id or "auto",
                }
                return None if is_notification else _jsonrpc_result(req_id, result)

            if method == "session/cancel":
                self._cancelled = True
                self.app.paused = True
                return None if is_notification else _jsonrpc_result(req_id, {"cancelled": True})

            if method == "session/prompt":
                self._cancelled = False
                self.app.paused = False
                prompt = str(params.get("prompt") or params.get("text") or "").strip()
                if not prompt and isinstance(params.get("content"), list):
                    prompt = "\n".join(
                        str(block.get("text") or "")
                        for block in params["content"]
                        if isinstance(block, dict) and block.get("type") == "text"
                    ).strip()
                if not prompt:
                    return _jsonrpc_error(req_id, -32602, "session/prompt requires non-empty 'prompt'")

                chunks: list[str] = []
                tool_events: list[str] = []

                def _on_tok(tok: str) -> None:
                    chunks.append(tok)
                    self._emit_notification(
                        "session/update",
                        {
                            "sessionId": self.app.session_id,
                            "update": {"kind": "token", "text": tok},
                        },
                    )

                def _on_tool(ev: str) -> None:
                    tool_events.append(ev)
                    self._emit_notification(
                        "session/update",
                        {
                            "sessionId": self.app.session_id,
                            "update": {"kind": "tool_event", "text": ev},
                        },
                    )

                res = await self.app.run_user_turn(prompt, on_token=_on_tok, on_tool_event=_on_tool)
                receipts = [r.format_compact(max_chars=500) for r in res.receipts]
                result = {
                    "sessionId": self.app.session_id,
                    "stopReason": "cancelled" if self._cancelled else "end_turn",
                    "answer": res.answer,
                    "chunks": chunks,
                    "toolEvents": tool_events,
                    "receipts": receipts,
                    "costUsd": round(float(self.app.telemetry.total_cost_usd), 6),
                    "promptTokens": int(self.app.telemetry.total_prompt_tokens),
                }
                return None if is_notification else _jsonrpc_result(req_id, result)

            # Iris-exclusive IDE extensions
            if method == "iris/xray":
                xray = build_workspace_xray(self.app.config.workspace_dir)
                result = {
                    "workspace": str(self.app.config.workspace_dir),
                    "xray": xray,
                }
                return None if is_notification else _jsonrpc_result(req_id, result)

            if method == "iris/undo":
                restored = self.app.engine.undo_last_turn()
                result = {"restored": list(restored)}
                return None if is_notification else _jsonrpc_result(req_id, result)

            if method == "iris/budget":
                report = self.app.spend_ledger.format_budget_report(self.app.config)
                result = {
                    "report": report,
                    "sessionCostUsd": round(float(self.app.telemetry.total_cost_usd), 6),
                    "singleTaskCapUsd": float(self.app.config.single_task_cap_usd),
                    "dailyCapUsd": float(self.app.config.daily_cap_usd),
                }
                return None if is_notification else _jsonrpc_result(req_id, result)

            if method == "iris/model":
                target = str(params.get("model") or params.get("target") or "").strip()
                msg = await self.app.handle_command(f"/model {target}".strip())
                result = {
                    "provider": self.app.config.active_provider,
                    "model": self.app.config.preferred_model_id or "auto",
                    "message": msg,
                }
                return None if is_notification else _jsonrpc_result(req_id, result)

            return None if is_notification else _jsonrpc_error(req_id, -32601, f"Method not found: {method}")
        except Exception as exc:  # noqa: BLE001
            return None if is_notification else _jsonrpc_error(req_id, -32000, str(exc))

    async def run_stdio(self) -> None:
        """Serve newline-delimited JSON-RPC 2.0 ACP over stdin/stdout."""

        def _write(obj: dict[str, Any]) -> None:
            sys.stdout.write(json.dumps(obj) + "\n")
            sys.stdout.flush()

        self._notify_fn = _write
        loop = asyncio.get_running_loop()
        while True:
            raw_line = await loop.run_in_executor(None, sys.stdin.readline)
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                _write(_jsonrpc_error(None, -32700, "Parse error"))
                continue
            resp = await self.handle_request(req)
            if resp is not None:
                _write(resp)


class ACPHttpServer:
    """Lightweight localhost HTTP/1.1 JSON-RPC server for ACP clients (`POST /acp`)."""

    def __init__(self, acp: ACPServer, *, host: str = "127.0.0.1", port: int = 8790) -> None:
        self.acp = acp
        self.host = host
        self.port = port

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            header_bytes = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            writer.close()
            await writer.wait_closed()
            return
        header_text = header_bytes.decode("latin-1", errors="replace")
        lines = header_text.split("\r\n")
        req_line = lines[0] if lines else ""
        content_len = 0
        for ln in lines[1:]:
            if ln.lower().startswith("content-length:"):
                try:
                    content_len = int(ln.split(":", 1)[1].strip())
                except ValueError:
                    content_len = 0
        body = await reader.readexactly(content_len) if content_len > 0 else b""
        if req_line.startswith("GET /health"):
            payload = json.dumps({"ok": True, "agent": "iris-agent", "version": __version__}).encode("utf-8")
            status = "200 OK"
        elif req_line.startswith("POST /acp"):
            try:
                req_obj = json.loads(body.decode("utf-8"))
                resp_obj = await self.acp.handle_request(req_obj)
                payload = json.dumps(resp_obj or {"ok": True}).encode("utf-8")
                status = "200 OK"
            except Exception as exc:  # noqa: BLE001
                payload = json.dumps(_jsonrpc_error(None, -32700, str(exc))).encode("utf-8")
                status = "400 Bad Request"
        else:
            payload = json.dumps({"error": "Use POST /acp or GET /health"}).encode("utf-8")
            status = "404 Not Found"

        resp = (
            f"HTTP/1.1 {status}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1") + payload
        writer.write(resp)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def serve_forever(self) -> None:
        server = await asyncio.start_server(self._handle_client, self.host, self.port)
        print(f"Iris ACP HTTP server listening on http://{self.host}:{self.port}/acp", flush=True)
        async with server:
            await server.serve_forever()
