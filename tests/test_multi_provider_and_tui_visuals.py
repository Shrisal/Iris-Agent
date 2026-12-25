"""Tests for 28-provider multi-provider routing (incl. Anthropic Messages API) and high-contrast TUI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from harness.cli.app import HarnessApp
from harness.cli.main import main as cli_main
from harness.cli.tui import THEMES, IrisTUI, format_command_output, get_theme, render_markdown
from harness.config.settings import HarnessConfig
from harness.router.models import ChatMessage, Role
from harness.router.providers import (
    PROVIDERS,
    build_anthropic_payload,
    get_provider,
    parse_anthropic_response,
    parse_provider_model,
)
from harness.router.router import AdaptiveModelRouter


def test_provider_registry_aliases_and_model_parsing() -> None:
    assert len(PROVIDERS) == 28
    assert get_provider("claude") is not None and get_provider("claude").id == "anthropic"
    assert get_provider("gemini") is not None and get_provider("gemini").id == "google"
    assert get_provider("grok") is not None and get_provider("grok").id == "xai"
    assert get_provider("glm") is not None and get_provider("glm").id == "zai"
    assert get_provider("moonshot") is not None and get_provider("moonshot").id == "kimi"
    assert get_provider("nim") is not None and get_provider("nim").id == "nvidia"
    assert get_provider("vllm") is not None and get_provider("vllm").id == "custom"

    # Explicit <provider>:<model>
    p, m = parse_provider_model("anthropic:claude-sonnet-4-5")
    assert p.id == "anthropic" and m == "claude-sonnet-4-5"

    p, m = parse_provider_model("groq:llama-3.3-70b-versatile")
    assert p.id == "groq" and m == "llama-3.3-70b-versatile"

    p, m = parse_provider_model("gemini:")
    assert p.id == "google" and m == "gemini-2.5-flash"

    # OpenRouter slash model with :tag MUST remain on openrouter!
    p, m = parse_provider_model("meta-llama/llama-3.3-70b-instruct:free")
    assert p.id == "openrouter" and m == "meta-llama/llama-3.3-70b-instruct:free"


def test_direct_openai_compatible_routing_and_streaming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk-dummytestkey000000000000")
    cfg = HarnessConfig(workspace_dir=tmp_path, active_provider="groq", preferred_model_id="llama-3.3-70b-versatile")
    seen_urls: list[str] = []
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        assert request.headers["Authorization"] == "Bearer gsk-dummytestkey000000000000"
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        assert "provider" not in body  # No OpenRouter-specific routing key
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Hi "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"Groq!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Hello from Groq"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            router = AdaptiveModelRouter(cfg, http_client=client)
            r1 = await router.chat(Role.EXECUTOR, [ChatMessage(role="user", content="ping")])
            assert r1.provider == "groq"
            assert r1.content == "Hello from Groq"
            assert seen_urls[0] == "https://api.groq.com/openai/v1/chat/completions"

            chunks: list[str] = []
            r2 = await router.chat(Role.EXECUTOR, [ChatMessage(role="user", content="stream")], on_token=chunks.append)
            assert "".join(chunks) == "Hi Groq!"
            assert r2.content == "Hi Groq!"

    asyncio.run(_run())


def test_anthropic_messages_api_translation_and_streaming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummytest00000000000")
    messages = [
        ChatMessage(role="system", content="You are Iris."),
        ChatMessage(role="user", content="Read a.py"),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=[{"id": "tu_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}],
        ),
        ChatMessage(role="tool", tool_call_id="tu_1", content="print(1)"),
        ChatMessage(role="tool", tool_call_id="tu_2", content="print(2)"),
    ]
    payload = build_anthropic_payload(
        model_id="claude-sonnet-4-5",
        messages=messages,
        tools=[{"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {}}}}],
        max_tokens=512,
    )
    assert payload["system"] == "You are Iris."
    # Consecutive tool results MUST merge into one user message
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant", "user"]
    assert payload["messages"][1]["content"][0]["type"] == "tool_use"
    assert len(payload["messages"][2]["content"]) == 2
    assert payload["tools"][0]["input_schema"]["type"] == "object"

    txt, tcs, fin, in_tok, out_tok = parse_anthropic_response(
        {
            "content": [
                {"type": "text", "text": "Done."},
                {"type": "tool_use", "id": "tu_9", "name": "write_file", "input": {"path": "x.py"}},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 22, "output_tokens": 9},
        }
    )
    assert txt == "Done." and tcs[0].name == "write_file" and fin == "tool_calls" and in_tok == 22 and out_tok == 9

    cfg = HarnessConfig(workspace_dir=tmp_path, active_provider="anthropic", preferred_model_id="claude-sonnet-4-5")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "sk-ant-dummytest00000000000"
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert str(request.url) == "https://api.anthropic.com/v1/messages"
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse = (
                'data: {"type":"message_start","message":{"usage":{"input_tokens":7}}}\n\n'
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello "}}\n\n'
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Claude!"}}\n\n'
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}\n\n'
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Reply from Anthropic"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 11, "output_tokens": 5},
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            router = AdaptiveModelRouter(cfg, http_client=client)
            r1 = await router.chat(Role.EXECUTOR, [ChatMessage(role="user", content="hi")])
            assert r1.provider == "anthropic" and r1.content == "Reply from Anthropic"

            chunks: list[str] = []
            r2 = await router.chat(Role.EXECUTOR, [ChatMessage(role="user", content="hi")], on_token=chunks.append)
            assert "".join(chunks) == "Hello Claude!" and r2.prompt_tokens == 7 and r2.completion_tokens == 3

    asyncio.run(_run())


def test_providers_cli_and_high_contrast_tui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    iris_home = tmp_path / ".iris"
    monkeypatch.setenv("IRIS_HOME", str(iris_home))

    assert cli_main(["provider", "list"]) == 0
    out = capsys.readouterr().out
    assert "Supported Providers (28)" in out
    assert "anthropic" in out and "groq" in out and "lmstudio" in out

    assert cli_main(["provider", "set", "anthropic", "claude-sonnet-4-5", "--global"]) == 0
    assert "anthropic" in capsys.readouterr().out

    app = HarnessApp(workspace_dir=tmp_path, iris_home=iris_home)
    assert app.config.active_provider == "anthropic"
    assert app.config.preferred_model_id == "claude-sonnet-4-5"

    tui = IrisTUI(app)
    assert "\033[" in tui.format_turn_divider(1)
    assert "❯ You ›" in tui.format_user_message("hello")
    assert "◆ Iris" in tui.format_assistant_header()
    ok_evt = tui.format_tool_event("  -> write_file(app.py) [OK 0.01s]")
    fail_evt = tui.format_tool_event("  -> run_command(test.py) [FAIL 0.30s]")
    assert "✓ OK" in ok_evt and "\033[92m" in ok_evt
    assert "✗ FAIL" in fail_evt and "\033[91m" in fail_evt

    md = render_markdown(
        "Summary:\n- Updated **core** `app.py` (app.py:42)\n```python\nprint(1)\n```",
        theme=get_theme("iris"),
        left_gutter=True,
    )
    assert "▎" in md and "•" in md and "**" not in md and "`" not in md and "╭─" in md
    assert "**" in render_markdown("**bold**", theme=THEMES["mono"])
    assert "\033[92m" in format_command_output("Lock 1 OK | exit=0 | $0.0012", theme=THEMES["iris"])
