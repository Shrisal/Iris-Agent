"""Phase 2 verification: batched tools, lazy mounting, observation folding, tool-call shim."""

from __future__ import annotations

import asyncio
from pathlib import Path

from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.context.redactor import SecretRedactor
from harness.router.models import ChatMessage
from harness.router.shim import ToolCallShim
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry, ToolSpec


def test_batched_core_tools_and_secret_blocking(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha line\nsecret=TOPSECRET9999\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta line\n", encoding="utf-8")
    envs = tmp_path / "ENVs"
    envs.mkdir()
    (envs / ".env.txt").write_text("API_KEY=DO_NOT_LEAK_ME\n", encoding="utf-8")

    redactor = SecretRedactor()
    redactor.register("TOPSECRET9999")
    cache = ObservationCache()
    reg = ToolRegistry(redactor=redactor)
    register_core_tools(reg, tmp_path, cache, redactor=redactor)

    async def _run() -> None:
        out = await reg.execute("read_files", {"paths": ["a.txt", "b.txt", "ENVs/.env.txt"]})
        assert "alpha line" in out
        assert "beta line" in out
        assert "TOPSECRET9999" not in out
        assert "DO_NOT_LEAK_ME" not in out
        assert "Blocked: secret env file" in out

        search_out = await reg.execute("search_files", {"patterns": ["alpha", "beta"]})
        assert "a.txt:1" in search_out
        assert "b.txt:1" in search_out

        edit_out = await reg.execute("edit_file", {"path": "b.txt", "target": "beta", "replacement": "BETA"})
        assert "Updated b.txt" in edit_out
        assert "BETA" in (tmp_path / "b.txt").read_text(encoding="utf-8")

    asyncio.run(_run())


def test_lazy_capability_group_mounting(tmp_path: Path) -> None:
    cache = ObservationCache()
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache)
    reg.register(
        ToolSpec(
            name="special_tool",
            description="Only mounted lazily",
            parameters={"type": "object", "properties": {}},
            handler=lambda: "special_ok",
            group="domain_x",
        )
    )

    core_names = [s["function"]["name"] for s in reg.get_schemas()]
    assert "special_tool" not in core_names

    async def _run() -> None:
        msg = await reg.execute("load_capability_group", {"group_name": "domain_x"})
        assert "Mounted capability group 'domain_x'" in msg
        after_names = [s["function"]["name"] for s in reg.get_schemas()]
        assert "special_tool" in after_names
        assert await reg.execute("special_tool", {}) == "special_ok"

        reg.unmount_lazy_groups()
        reset_names = [s["function"]["name"] for s in reg.get_schemas()]
        assert "special_tool" not in reset_names

    asyncio.run(_run())


def test_asymmetric_observation_folding_and_reexpansion(tmp_path: Path) -> None:
    cache = ObservationCache(persist_dir=tmp_path / "obs")
    folder = ObservationFolder(cache=cache, fold_after_turns=2, fold_min_chars=200)
    bulky = "\n".join(f"log line {i}: payload data for testing folding" for i in range(40))

    messages = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="check logs"),
        ChatMessage(role="assistant", content="", tool_calls=[{"id": "c1", "type": "function", "function": {"name": "read_files", "arguments": "{}"}}]),
        ChatMessage(role="tool", name="read_files", tool_call_id="c1", content=bulky),  # old after 2 assistant turns
        ChatMessage(role="assistant", content="turn 2"),
        ChatMessage(role="tool", name="search_files", tool_call_id="c2", content=bulky),  # only 1 assistant turn after -> stays raw!
        ChatMessage(role="assistant", content="turn 3"),
    ]

    folded, saved = folder.fold_messages(messages)
    assert saved > 100
    assert folded[3].content.startswith("[Folded obs_001")
    assert folded[5].content == bulky  # Recent observation kept 100% raw!

    # Re-expand from cache on demand
    obs = cache.get("obs_001")
    assert obs is not None
    assert obs.raw_content == bulky


def test_tool_call_shim_roundtrip() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_files",
                "description": "Read files",
                "parameters": {"type": "object", "properties": {"paths": {"type": "array"}}, "required": ["paths"]},
            },
        }
    ]
    injected = ToolCallShim.inject_shim_instructions([ChatMessage(role="user", content="hi")], tools)
    assert injected[0].role == "system"
    assert "read_files" in injected[0].content

    raw = 'Sure, reading now.\n<tool_call>{"name": "read_files", "arguments": {"paths": ["PLAN.md"]}}</tool_call>'
    cleaned, calls = ToolCallShim.parse_text_tool_calls(raw)
    assert "Sure, reading now." in cleaned
    assert "<tool_call>" not in cleaned
    assert len(calls) == 1
    assert calls[0].name == "read_files"
    assert calls[0].arguments == {"paths": ["PLAN.md"]}
    assert calls[0].source == "shim"
