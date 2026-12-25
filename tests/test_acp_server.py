"""Unit tests for Phase 3.1: `iris acp` Agent Client Protocol server."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from harness.acp.server import ACP_PROTOCOL_VERSION, ACPServer
from harness.cli.app import HarnessApp
from harness.cli.main import build_parser
from harness.core.engine import EngineResult
from harness.core.executor import StepReceipt
from harness.core.triage import ExecutionPath


def test_acp_initialize_session_and_extensions(tmp_path: Path) -> None:
    app = HarnessApp(workspace_dir=tmp_path, iris_home=tmp_path / ".iris")
    server = ACPServer(app)

    async def _run() -> None:
        init = await server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init is not None
        assert init["result"]["protocolVersion"] == ACP_PROTOCOL_VERSION
        assert "iris/undo" in init["result"]["agentCapabilities"]["irisExtensions"]

        sess = await server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "session/new"})
        assert sess is not None and sess["result"]["sessionId"]

        xray = await server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "iris/xray"})
        assert xray is not None and "xray" in xray["result"]

        budget = await server.handle_request({"jsonrpc": "2.0", "id": 4, "method": "iris/budget"})
        assert budget is not None and "singleTaskCapUsd" in budget["result"]

        model = await server.handle_request(
            {"jsonrpc": "2.0", "id": 5, "method": "iris/model", "params": {"model": "groq:llama-3.3-70b-versatile"}}
        )
        assert model is not None and model["result"]["provider"] == "groq"

        undo = await server.handle_request({"jsonrpc": "2.0", "id": 6, "method": "iris/undo"})
        assert undo is not None and isinstance(undo["result"]["restored"], list)

        cancel = await server.handle_request({"jsonrpc": "2.0", "id": 7, "method": "session/cancel"})
        assert cancel is not None and cancel["result"]["cancelled"] is True

        # Notifications produce no response
        notif = await server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert notif is None

    asyncio.run(_run())


def test_acp_session_prompt_streams_and_returns_receipt(tmp_path: Path) -> None:
    app = HarnessApp(workspace_dir=tmp_path, iris_home=tmp_path / ".iris")
    seen_notifications: list[dict[str, Any]] = []

    async def _fake_turn(prompt: str, *, on_token=None, on_tool_event=None, **kwargs):
        if on_token:
            on_token("Hello ")
            on_token("IDE!")
        if on_tool_event:
            on_tool_event("read_files [OK]")
        return EngineResult(
            path=ExecutionPath.FAST,
            answer="Hello IDE!",
            receipts=[StepReceipt(step_index=1, profile="builder", objective=prompt, summary="done")],
        )

    app.run_user_turn = _fake_turn  # type: ignore[method-assign]
    server = ACPServer(app)
    server._notify_fn = seen_notifications.append  # noqa: SLF001

    resp = asyncio.run(
        server.handle_request(
            {"jsonrpc": "2.0", "id": 10, "method": "session/prompt", "params": {"prompt": "check status"}}
        )
    )
    assert resp is not None
    assert resp["result"]["stopReason"] == "end_turn"
    assert resp["result"]["answer"] == "Hello IDE!"
    assert resp["result"]["chunks"] == ["Hello ", "IDE!"]
    assert any(n["method"] == "session/update" for n in seen_notifications)


def test_cli_acp_parser() -> None:
    args = build_parser().parse_args(["acp", "--http", "--port", "9001"])
    assert args.command == "acp" and args.http is True and args.port == 9001
