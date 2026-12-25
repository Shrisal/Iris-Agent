"""Pure-Python JSON-RPC 2.0 MCP client supporting stdio and Streamable HTTP/SSE transports."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx

from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor
from harness.mcp.config import MCPServerConfig

_SAFE_ENV_BASELINE = (
    "PATH",
    "SYSTEMROOT",
    "PATHEXT",
    "COMSPEC",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "TEMP",
    "TMP",
    "PYTHONIOENCODING",
    "LANG",
    "LC_ALL",
)

_PROTOCOL_VERSION = "2024-11-05"


class MCPClientError(RuntimeError):
    """Raised on MCP transport or JSON-RPC protocol errors."""


def build_scrubbed_env(config: MCPServerConfig, parent_env: dict[str, str] | None = None) -> dict[str, str]:
    """Construct a minimal subprocess environment that never leaks unallowlisted secrets."""
    src = parent_env if parent_env is not None else os.environ
    env: dict[str, str] = {}
    for key in _SAFE_ENV_BASELINE:
        val = src.get(key)
        if val is not None:
            env[key] = val
    for key in config.env_allowlist:
        val = src.get(key)
        if val is not None:
            env[key] = val
    for key, val in config.env.items():
        env[str(key)] = str(val)
    return env


def _parse_sse_json(text: str) -> dict[str, Any]:
    """Extract the last JSON-RPC payload from a text/event-stream response body."""
    data_lines: list[str] = []
    last_obj: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines.clear()
                try:
                    parsed = json.loads(payload)
                    if isinstance(parsed, dict):
                        last_obj = parsed
                except json.JSONDecodeError:
                    continue
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        try:
            parsed = json.loads("\n".join(data_lines))
            if isinstance(parsed, dict):
                last_obj = parsed
        except json.JSONDecodeError:
            pass
    if last_obj is None:
        raise MCPClientError("No valid JSON-RPC payload found in SSE response.")
    return last_obj


class MCPClient:
    """Async MCP client over local `stdio` or remote Streamable `http`/`sse`."""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        redactor: SecretRedactor | None = None,
        timeout_sec: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.redactor = redactor or DEFAULT_REDACTOR
        self.timeout_sec = timeout_sec
        self._http_transport = transport
        self._proc: asyncio.subprocess.Process | None = None
        self._http_client: httpx.AsyncClient | None = None
        self._session_id: str | None = None
        self._next_id = 1
        self._connected = False
        self._lock = asyncio.Lock()
        self.server_info: dict[str, Any] = {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self) -> dict[str, Any]:
        """Open transport and perform MCP `initialize` handshake."""
        async with self._lock:
            if self._connected:
                return self.server_info
            if self.config.transport == "stdio":
                if not self.config.command:
                    raise MCPClientError(f"MCP server '{self.config.name}' has no command configured.")
                env = build_scrubbed_env(self.config)
                self._proc = await asyncio.create_subprocess_exec(
                    self.config.command,
                    *self.config.args,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                )
            else:
                if not self.config.url:
                    raise MCPClientError(f"MCP server '{self.config.name}' has no URL configured.")
                headers = {
                    "Accept": "application/json, text/event-stream",
                    "Content-Type": "application/json",
                }
                headers.update(self.config.headers)
                self._http_client = httpx.AsyncClient(
                    timeout=self.timeout_sec,
                    headers=headers,
                    transport=self._http_transport,
                )
            self._connected = True
            try:
                result = await self._request_locked(
                    "initialize",
                    {
                        "protocolVersion": _PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "iris-agent", "version": "0.5.0"},
                    },
                )
                self.server_info = result if isinstance(result, dict) else {}
                await self._notify_locked("notifications/initialized", {})
                return self.server_info
            except Exception:
                await self._close_locked()
                raise

    async def close(self) -> None:
        async with self._lock:
            await self._close_locked()

    async def _close_locked(self) -> None:
        self._connected = False
        self._session_id = None
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.stdin is not None and not proc.stdin.is_closing():
                    proc.stdin.close()
                if proc.returncode is None:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
            except OSError:
                pass
        if self._http_client is not None:
            client = self._http_client
            self._http_client = None
            await client.aclose()

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        async with self._lock:
            if not self._connected:
                await self._reconnect_locked()
            try:
                return await self._request_locked(method, params or {})
            except (MCPClientError, httpx.TransportError, BrokenPipeError, ConnectionError):
                await self._reconnect_locked()
                return await self._request_locked(method, params or {})

    async def _reconnect_locked(self) -> None:
        await self._close_locked()
        if self.config.transport == "stdio":
            env = build_scrubbed_env(self.config)
            self._proc = await asyncio.create_subprocess_exec(
                self.config.command,
                *self.config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
        else:
            headers = {
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            }
            headers.update(self.config.headers)
            self._http_client = httpx.AsyncClient(
                timeout=self.timeout_sec,
                headers=headers,
                transport=self._http_transport,
            )
        self._connected = True
        self.server_info = await self._request_locked(
            "initialize",
            {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "iris-agent", "version": "0.5.0"},
            },
        )
        await self._notify_locked("notifications/initialized", {})

    async def _notify_locked(self, method: str, params: dict[str, Any]) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if self.config.transport == "stdio":
            if self._proc is None or self._proc.stdin is None:
                return
            line = (json.dumps(payload) + "\n").encode("utf-8")
            self._proc.stdin.write(line)
            await self._proc.stdin.drain()
        elif self._http_client is not None:
            hdrs = {"Mcp-Session-Id": self._session_id} if self._session_id else {}
            try:
                await self._http_client.post(self.config.url, json=payload, headers=hdrs)
            except httpx.HTTPError:
                pass

    async def _request_locked(self, method: str, params: dict[str, Any]) -> Any:
        req_id = self._next_id
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}

        if self.config.transport == "stdio":
            resp_obj = await self._stdio_exchange(req_id, payload)
        else:
            resp_obj = await self._http_exchange(payload)

        if "error" in resp_obj and resp_obj["error"]:
            err = resp_obj["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise MCPClientError(f"MCP error from '{self.config.name}' on {method}: {msg}")
        return resp_obj.get("result")

    async def _stdio_exchange(self, req_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise MCPClientError(f"MCP stdio process for '{self.config.name}' is not running.")
        self._proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
        await self._proc.stdin.drain()

        while True:
            raw_line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=self.timeout_sec)
            if not raw_line:
                raise MCPClientError(f"MCP server '{self.config.name}' closed stdout unexpectedly.")
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            # Skip server-initiated notifications while awaiting our response ID
            if "id" not in msg or msg.get("id") != req_id:
                continue
            return msg

    async def _http_exchange(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._http_client is None:
            raise MCPClientError(f"MCP HTTP client for '{self.config.name}' is not connected.")
        hdrs = {"Mcp-Session-Id": self._session_id} if self._session_id else {}
        resp = await self._http_client.post(self.config.url, json=payload, headers=hdrs)
        sid = resp.headers.get("mcp-session-id") or resp.headers.get("Mcp-Session-Id")
        if sid:
            self._session_id = sid
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/event-stream" in ctype:
            return _parse_sse_json(resp.text)
        data = resp.json()
        if not isinstance(data, dict):
            raise MCPClientError(f"Invalid JSON-RPC response from '{self.config.name}'.")
        return data

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self._request("tools/list", {})
        if isinstance(result, dict):
            tools = result.get("tools") or []
            if isinstance(tools, list):
                return [t for t in tools if isinstance(t, dict) and t.get("name")]
        return []

    async def list_resources(self) -> list[dict[str, Any]]:
        result = await self._request("resources/list", {})
        if isinstance(result, dict):
            items = result.get("resources") or []
            if isinstance(items, list):
                return [r for r in items if isinstance(r, dict)]
        return []

    async def list_prompts(self) -> list[dict[str, Any]]:
        result = await self._request("prompts/list", {})
        if isinstance(result, dict):
            items = result.get("prompts") or []
            if isinstance(items, list):
                return [p for p in items if isinstance(p, dict)]
        return []

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        result = await self._request("tools/call", {"name": name, "arguments": arguments or {}})
        text = self._format_tool_result(result)
        return self.redactor.redact_text(text)

    @staticmethod
    def _format_tool_result(result: Any) -> str:
        if isinstance(result, str):
            return result
        if not isinstance(result, dict):
            return json.dumps(result)
        parts: list[str] = []
        content = result.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(str(item.get("text") or ""))
                    else:
                        parts.append(json.dumps(item))
                else:
                    parts.append(str(item))
        elif content is not None:
            parts.append(str(content))
        else:
            parts.append(json.dumps(result))
        joined = "\n".join(p for p in parts if p)
        if result.get("isError"):
            return f"Error: {joined or 'MCP tool returned isError=true'}"
        return joined or "(empty result)"
