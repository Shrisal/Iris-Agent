"""Plan_v14 verification tests: mixed line-prefix sanitizer, batch fenced-JSON parity, Windows UTF-8 hint, reasoning toggle."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.xray import build_workspace_xray_with_preload
from harness.router.models import ChatMessage, ModelInfo, Role
from harness.router.router import AdaptiveModelRouter
from harness.router.shim import ToolCallShim
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_mixed_numbered_unnumbered_edit_replacement_sanitized(tmp_path: Path) -> None:
    app = tmp_path / "app.py"
    app.write_text("def foo():\n    return 1\n", encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        # Mixed line numbers (line 1 and 3 numbered, line 2 NOT numbered!)
        out = await reg.execute(
            "edit_file",
            {
                "path": "app.py",
                "target": "def foo():\n    return 1",
                "replacement": "1: def foo():\n    x = 1\n2:     return x",
            },
        )
        assert out.startswith("Updated app.py")
        assert app.read_text(encoding="utf-8") == "def foo():\n    x = 1\n    return x\n"

    asyncio.run(_run())


def test_batch_router_fenced_json_tool_call_and_alt_shapes(tmp_path: Path) -> None:
    # 1. Alternative shapes filtered by allowed_names
    _, calls_tc = ToolCallShim.parse_text_tool_calls(
        '```json\n{"tool_calls": [{"function": {"name": "read_files", "arguments": {"paths": ["a.py"]}}}, {"name": "not_allowed", "arguments": {}}]}\n```',
        allowed_names={"read_files"},
    )
    assert len(calls_tc) == 1
    assert calls_tc[0].name == "read_files"
    assert calls_tc[0].arguments == {"paths": ["a.py"]}

    # 2. Batch _dispatch_openrouter parses fenced JSON tool calls
    async def _handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "meta-llama/test",
                "provider": "DeepInfra",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": 'Let me read it:\n```json\n{"name": "read_files", "arguments": {"paths": ["x.py"]}}\n```',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8},
            },
        )

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    model = ModelInfo(
        model_id="meta-llama/test",
        name="Test",
        prompt_cost=0.10e-6,
        completion_cost=0.30e-6,
        request_cost=0.0,
        image_cost=0.0,
        supports_native_tools=True,
        provider="openrouter",
    )
    tools = [{"type": "function", "function": {"name": "read_files", "description": "Read", "parameters": {"type": "object"}}}]

    async def _run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        router = AdaptiveModelRouter(cfg, api_key="sk-or-test", http_client=client)
        resp = await router.chat(Role.EXECUTOR, [ChatMessage(role="user", content="hi")], tools=tools, force_model=model)
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "read_files"
        assert resp.used_tool_shim is True
        await client.aclose()

    asyncio.run(_run())


def test_windows_open_without_encoding_ast_hint_and_actionable_badge(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    csv_path.write_bytes("id,name\n1,René\n".encode("cp1252"))
    xray, _ = build_workspace_xray_with_preload(tmp_path)
    assert "NON-UTF8: CP1252/LATIN-1 -> read fallback, write UTF-8" in xray

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        out_bad = await reg.execute(
            "write_file",
            {"path": "bad_io.py", "content": "with open('out.csv', 'w') as f:\n    f.write('hi')\n"},
        )
        out_good = await reg.execute(
            "write_file",
            {"path": "good_io.py", "content": "with open('out.csv', 'w', encoding='utf-8') as f:\n    f.write('hi')\n"},
        )
        if os.name == "nt":
            assert "[AST Hint: writing text/CSV with legacy or default non-UTF-8 encoding;" in out_bad
            assert "AST Hint" not in out_good

    asyncio.run(_run())


def test_reasoning_disabled_on_executor_with_400_fallback(tmp_path: Path) -> None:
    seen_payloads: list[dict] = []

    async def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        if "reasoning" in body and len(seen_payloads) == 1:
            return httpx.Response(400, text='{"error": {"message": "unsupported parameter: reasoning"}}')
        return httpx.Response(
            200,
            json={
                "model": "deepseek/test",
                "provider": "Parasail",
                "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    model = ModelInfo(
        model_id="deepseek/test",
        name="Test Reasoning",
        prompt_cost=0.26e-6,
        completion_cost=0.38e-6,
        request_cost=0.0,
        image_cost=0.0,
        supports_native_tools=True,
        supports_reasoning=True,
        is_hybrid_reasoning=True,
        provider="openrouter",
    )

    async def _run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        router = AdaptiveModelRouter(cfg, api_key="sk-or-test", http_client=client)
        # Executor sends reasoning={"enabled": False}, gets 400, retries without reasoning
        resp = await router.chat(Role.EXECUTOR, [ChatMessage(role="user", content="hi")], force_model=model)
        assert resp.content == "OK"
        assert seen_payloads[0]["reasoning"] == {"enabled": False}
        assert "reasoning" not in seen_payloads[1]

        # Planner keeps full reasoning (omits reasoning: disabled)
        await router.chat(Role.PLANNER, [ChatMessage(role="user", content="plan")], force_model=model)
        assert "reasoning" not in seen_payloads[2]
        await client.aclose()

    asyncio.run(_run())
