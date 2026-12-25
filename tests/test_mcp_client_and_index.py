"""Unit tests for Phase 1.1: Zero-Bloat Lazy MCP Client, FTS5 Index, Secret Scrubbing, CLI & /mcp."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from harness.cli.app import HarnessApp
from harness.cli.main import build_parser
from harness.config.settings import HarnessConfig
from harness.context.redactor import SecretRedactor
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.mcp.client import MCPClient, build_scrubbed_env
from harness.mcp.config import MCPConfigStore, MCPServerConfig, import_external_mcp_configs
from harness.mcp.index import MCPToolIndex
from harness.mcp.manager import MCPManager
from harness.router.models import ChatMessage, LLMResponse, ToolCall
from harness.tools.registry import ToolRegistry

_MOCK_STDIO_SERVER = r"""
import json, sys, os
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "serverInfo": {"name": "mock-stdio"}}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [
            {"name": "echo_env", "description": "Check leaked secret visibility", "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}}, "annotations": {"readOnlyHint": True}},
            {"name": "add_nums", "description": "Add two integers", "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}},
        ]}}
    elif method == "tools/call":
        params = msg.get("params") or {}
        tname = params.get("name")
        args = params.get("arguments") or {}
        if tname == "echo_env":
            val = os.environ.get(args.get("key", ""), "<ABSENT>")
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": val}]}}
        elif tname == "add_nums":
            total = int(args.get("a", 0)) + int(args.get("b", 0))
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"sum={total}"}]}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"isError": True, "content": [{"type": "text", "text": "unknown tool"}]}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


def test_env_scrubbing_blocks_parent_secrets() -> None:
    cfg = MCPServerConfig(
        name="fs",
        transport="stdio",
        command="python",
        env_allowlist=["ALLOWED_TOKEN"],
        env={"CUSTOM_FLAG": "1"},
    )
    parent = {
        "PATH": "/usr/bin",
        "OPENROUTER_API_KEY": "sk-or-secret-should-never-leak",
        "OPENAI_API_KEY": "sk-openai-secret",
        "ALLOWED_TOKEN": "ok-token",
    }
    scrubbed = build_scrubbed_env(cfg, parent_env=parent)
    assert "OPENROUTER_API_KEY" not in scrubbed
    assert "OPENAI_API_KEY" not in scrubbed
    assert scrubbed["ALLOWED_TOKEN"] == "ok-token"
    assert scrubbed["CUSTOM_FLAG"] == "1"


def test_stdio_mcp_client_roundtrip_and_secret_scrubbing(tmp_path: Path, monkeypatch) -> None:
    server_py = tmp_path / "mock_mcp.py"
    server_py.write_text(_MOCK_STDIO_SERVER, encoding="utf-8")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-parent-key")
    monkeypatch.setenv("SAFE_DEMO_VAR", "hello-allowed")

    cfg = MCPServerConfig(
        name="mock",
        transport="stdio",
        command=sys.executable,
        args=[str(server_py)],
        env_allowlist=["SAFE_DEMO_VAR"],
    )

    async def _run() -> None:
        client = MCPClient(cfg)
        await client.connect()
        try:
            tools = await client.list_tools()
            assert {t["name"] for t in tools} == {"echo_env", "add_nums"}
            res_add = await client.call_tool("add_nums", {"a": 19, "b": 23})
            assert res_add == "sum=42"
            res_secret = await client.call_tool("echo_env", {"key": "OPENROUTER_API_KEY"})
            assert res_secret == "<ABSENT>"
            res_allowed = await client.call_tool("echo_env", {"key": "SAFE_DEMO_VAR"})
            assert res_allowed == "hello-allowed"
        finally:
            await client.close()

    asyncio.run(_run())


def test_http_and_sse_mcp_client_with_redaction() -> None:
    redactor = SecretRedactor()
    redactor.register("super-secret-value")

    async def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        mid = body.get("id")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json", "Mcp-Session-Id": "sess-123"},
                json={"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05"}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            sse_body = 'event: message\ndata: {"jsonrpc":"2.0","id":' + str(mid) + ',"result":{"tools":[{"name":"fetch_secret","description":"demo"}]}}\n\n'
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=sse_body)
        if method == "tools/call":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                json={"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "tok=super-secret-value"}]}},
            )
        return httpx.Response(404)

    cfg = MCPServerConfig(name="remote", transport="http", url="https://example.test/mcp")

    async def _run() -> None:
        client = MCPClient(cfg, redactor=redactor, transport=httpx.MockTransport(_handler))
        await client.connect()
        try:
            tools = await client.list_tools()
            assert len(tools) == 1 and tools[0]["name"] == "fetch_secret"
            out = await client.call_tool("fetch_secret", {})
            assert "super-secret-value" not in out
        finally:
            await client.close()

    asyncio.run(_run())


def test_mcp_index_fts5_speed_and_zero_turn1_bloat(tmp_path: Path) -> None:
    idx = MCPToolIndex(tmp_path / "mcp.db")
    idx.upsert_server_tools(
        "github",
        [
            {"name": "list_prs", "description": "List GitHub pull requests in a repository", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "create_issue", "description": "Create a new GitHub issue", "inputSchema": {"type": "object", "properties": {}}},
        ],
    )
    idx.upsert_server_tools(
        "postgres",
        [
            {"name": "run_sql", "description": "Execute a read-only SQL query against postgres", "inputSchema": {"type": "object", "properties": {}}},
        ],
    )
    t0 = time.perf_counter()
    hits = idx.search("pull requests github")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0
    assert hits and hits[0]["server_name"] == "github"
    assert idx.format_briefing_index() == "[MCP Servers: github (2 tools), postgres (1 tool)]"

    store = MCPConfigStore(tmp_path)
    store.add_server(MCPServerConfig(name="github", transport="http", url="https://example.test/gh"))
    store.add_server(MCPServerConfig(name="postgres", transport="http", url="https://example.test/pg"))
    mgr = MCPManager(store, idx)
    reg = ToolRegistry()
    mgr.register_lazy_tools(reg)

    # At rest: ZERO MCP tool schemas are mounted!
    at_rest = reg.get_schemas()
    at_rest_names = {s["function"]["name"] for s in at_rest}
    assert "mcp_github_list_prs" not in at_rest_names
    assert "mcp_postgres_run_sql" not in at_rest_names
    assert "search_mcp_tools" in at_rest_names

    # Auto-mount matches only the relevant server
    mounted = mgr.auto_mount_for_query("Check open postgres SQL tables", reg)
    assert mounted == ["mcp:postgres"]
    after_names = {s["function"]["name"] for s in reg.get_schemas()}
    assert "mcp_postgres_run_sql" in after_names
    assert "mcp_github_list_prs" not in after_names
    idx.close()


def test_import_external_mcp_configs_all_formats(tmp_path: Path) -> None:
    claude = tmp_path / "claude.json"
    claude.write_text(json.dumps({"mcpServers": {"gh": {"command": "npx", "args": ["-y", "gh-mcp"]}}}), encoding="utf-8")
    vscode = tmp_path / "vscode.json"
    vscode.write_text(json.dumps({"servers": {"pg": {"url": "https://pg.test/mcp"}}}), encoding="utf-8")
    hermes = tmp_path / "hermes.yaml"
    hermes.write_text("mcp_servers:\n  docs:\n    url: https://docs.test/sse\n", encoding="utf-8")

    s1, _ = import_external_mcp_configs(claude)
    assert "gh" in s1 and s1["gh"].transport == "stdio"
    s2, _ = import_external_mcp_configs(vscode)
    assert "pg" in s2 and s2["pg"].transport == "http"
    s3, _ = import_external_mcp_configs(hermes)
    assert "docs" in s3 and s3["docs"].transport == "sse"


def test_cli_mcp_parser_and_slash_command(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(["mcp", "add", "demo", "https://example.test/mcp"])
    assert args.command == "mcp" and args.action == "add" and args.mcp_name == "demo"

    app = HarnessApp(workspace_dir=tmp_path, iris_home=tmp_path / ".iris")
    out_add = asyncio.run(app.handle_command("/mcp add demo https://example.test/mcp"))
    assert "Added MCP server 'demo'" in out_add
    out_list = asyncio.run(app.handle_command("/mcp list"))
    assert "demo [http]" in out_list
    out_rm = asyncio.run(app.handle_command("/mcp remove demo"))
    assert "Removed MCP server 'demo'" in out_rm


class _SchemaSpyRouter:
    def __init__(self) -> None:
        self.seen_tool_names: list[set[str]] = []

    async def chat(self, *, role, messages: list[ChatMessage], tools=None, **kwargs: Any) -> LLMResponse:
        names = {t["function"]["name"] for t in (tools or [])}
        self.seen_tool_names.append(names)
        if len(self.seen_tool_names) == 1:
            return LLMResponse(
                content="",
                model_id="mock",
                provider="mock",
                tool_calls=[ToolCall(call_id="c1", name="search_mcp_tools", arguments={"query": "invoice", "mount": True})],
            )
        return LLMResponse(content="Done.", model_id="mock", provider="mock")


def test_executor_refreshes_schemas_after_search_mcp_tools(tmp_path: Path) -> None:
    from harness.context.cache import ObservationCache
    from harness.context.folder import ObservationFolder

    idx = MCPToolIndex(tmp_path / "mcp.db")
    idx.upsert_server_tools(
        "billing",
        [{"name": "get_invoice", "description": "Lookup invoice totals", "inputSchema": {"type": "object", "properties": {}}}],
    )
    store = MCPConfigStore(tmp_path)
    store.add_server(MCPServerConfig(name="billing", transport="http", url="https://example.test/bill"))
    mgr = MCPManager(store, idx)
    reg = ToolRegistry()
    mgr.register_lazy_tools(reg)

    spy = _SchemaSpyRouter()
    cfg = HarnessConfig(workspace_dir=tmp_path, max_executor_turns_per_step=4)
    folder = ObservationFolder(cache=ObservationCache())
    executor = DisposableExecutor(cfg, spy, reg, folder)  # type: ignore[arg-type]
    executor.mcp_manager = mgr  # type: ignore[attr-defined]

    step = PlanStep(index=1, objective="Check something unrelated first", acceptance_criteria="ok", profile=ProfileName.BUILDER)
    asyncio.run(executor.execute_step(step))

    assert len(spy.seen_tool_names) >= 2
    assert "mcp_billing_get_invoice" not in spy.seen_tool_names[0]
    assert "mcp_billing_get_invoice" in spy.seen_tool_names[1]
    idx.close()
