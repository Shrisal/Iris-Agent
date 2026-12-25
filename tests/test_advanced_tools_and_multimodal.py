"""Unit tests for Phase 4.3 (`delegate_task` + `execute_code`) and Phase 4.4 (`/attach` + Voice)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from harness.core.executor import StepReceipt
from harness.tools.advanced_tools import register_advanced_tools
from harness.tools.multimodal import VoiceEngine, format_multimodal_blocks, load_attachment
from harness.tools.registry import ToolRegistry


def test_advanced_group_zero_turn1_tokens_and_execute_code(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-must-not-leak")
    reg = ToolRegistry()
    register_advanced_tools(reg, tmp_path)

    at_rest = {s["function"]["name"] for s in reg.get_schemas()}
    assert "execute_code" not in at_rest and "delegate_task" not in at_rest

    reg.mount_group("advanced")
    mounted = {s["function"]["name"] for s in reg.get_schemas()}
    assert {"execute_code", "delegate_task"}.issubset(mounted)

    out = asyncio.run(
        reg.execute(
            "execute_code",
            {"code": "import os; print('LEAKED=' + str('OPENROUTER_API_KEY' in os.environ)); print(6*7)"},
        )
    )
    assert "[exit=0]" in out
    assert "LEAKED=False" in out
    assert "42" in out


def test_delegate_task_concurrent_fan_out(tmp_path: Path) -> None:
    seen: list[str] = []

    class _FakeExecutor:
        async def execute_step(self, step):
            seen.append(step.objective)
            return StepReceipt(step_index=step.index, profile="explorer", objective=step.objective, summary=f"found:{step.objective}")

    fake_engine = SimpleNamespace(config=SimpleNamespace(single_task_cap_usd=0.06), executor=_FakeExecutor())
    reg = ToolRegistry()
    register_advanced_tools(reg, tmp_path, engine=fake_engine)
    reg.mount_group("advanced")

    out = asyncio.run(reg.execute("delegate_task", {"tasks": ["scan pkg A", "scan pkg B"], "budget_share": 0.5}))
    assert len(seen) == 2
    assert "found:scan pkg A" in out and "found:scan pkg B" in out
    assert "budget_slice=$0.01500" in out


def test_multimodal_attachments_and_voice_status(tmp_path: Path) -> None:
    png = tmp_path / "shot.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    att_img = load_attachment(png)
    assert att_img.kind == "image" and att_img.data_uri.startswith("data:image/png;base64,")

    txt = tmp_path / "note.txt"
    txt.write_text("hello multimodal", encoding="utf-8")
    att_txt = load_attachment(txt)
    assert att_txt.kind == "text" and "hello multimodal" in att_txt.text_excerpt

    blocks = format_multimodal_blocks("Describe these", [att_img, att_txt])
    assert blocks[0]["type"] == "text"
    assert blocks[1]["type"] == "image_url"
    assert blocks[2]["type"] == "text"

    st = VoiceEngine().status()
    assert "install_hint" in st and "ready_tts" in st
