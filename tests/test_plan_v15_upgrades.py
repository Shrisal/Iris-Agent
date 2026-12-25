"""Plan_v15 verification tests: strict hybrid-reasoning, Turn-1 guard, 16k code retention, bare-path & CSV/UTF-8 hints."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.router.catalog import _tag_capabilities
from harness.router.models import ChatMessage, LLMResponse, ModelInfo
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_is_hybrid_reasoning_strict_only_for_deepseek_r1_v32() -> None:
    qwen = ModelInfo(
        model_id="qwen/qwen3-235b-a22b-2507",
        name="Qwen3 235B Instruct",
        description="Strong reasoning and coding instruct model",
        raw_supported_params=["tools", "reasoning"],
    )
    llama = ModelInfo(
        model_id="meta-llama/llama-3.3-70b-instruct",
        name="Llama 3.3 70B",
        description="General reasoning instruct model",
        raw_supported_params=["tools", "reasoning"],
    )
    deepseek = ModelInfo(
        model_id="deepseek/deepseek-v3.2",
        name="DeepSeek V3.2",
        description="Hybrid reasoning model",
        raw_supported_params=["tools", "reasoning"],
    )
    _tag_capabilities(qwen)
    _tag_capabilities(llama)
    _tag_capabilities(deepseek)
    assert qwen.is_hybrid_reasoning is False
    assert llama.is_hybrid_reasoning is False
    assert deepseek.is_hybrid_reasoning is True


def test_turn1_zero_tool_forfeit_guard_continues(tmp_path: Path) -> None:
    class _ForfeitOnceRouter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(content="Let me fix it.", tool_calls=[], model_id="m", provider="m")
            return LLMResponse(content="Fixed and verified.", tool_calls=[], model_id="m", provider="m")

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache)
    router = _ForfeitOnceRouter()
    ex = DisposableExecutor(cfg, router, reg, folder)  # type: ignore[arg-type]

    async def _run() -> None:
        step = PlanStep(index=1, profile="builder", objective="Fix bug.py and run tests", acceptance_criteria="ok")
        receipt = await ex.execute_step(step)
        # Turn 1 zero-tool nudge + Turn 2 zero-mutation nudge -> 3 calls total when router emits 0 tools
        assert router.calls == 3
        assert receipt.summary == "Fixed and verified."

    asyncio.run(_run())


def test_batched_6000_char_code_read_not_folded_after_2_turns(tmp_path: Path) -> None:
    cache = ObservationCache(persist_dir=tmp_path / "obs")
    folder = ObservationFolder(cache=cache, fold_after_turns=2, fold_min_chars=400, fold_threshold_tokens=500)
    code_6k = "=== pkg/etl.py (lines 1-200 of 200) ===\n" + ("x = 1234567890\n" * 400)
    assert len(code_6k) > 5_000 and len(code_6k) < 16_000

    msgs = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="fix etl"),
        ChatMessage(role="assistant", content="t1"),
        ChatMessage(role="tool", name="read_files", tool_call_id="c1", content=code_6k),
        ChatMessage(role="assistant", content="t2"),
        ChatMessage(role="assistant", content="t3"),
    ]
    folded, _ = folder.fold_messages(msgs)
    assert folded[3].content == code_6k


def test_bare_basename_auto_resolution_and_csv_nonutf8_ast_hints(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_pipeline.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (tmp_path / "raw.csv").write_bytes("id,name\n1,René\n".encode("cp1252"))

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        out_read = await reg.execute("read_files", {"paths": ["test_pipeline.py"]})
        assert "def test_ok():" in out_read

        out_utf8 = await reg.execute(
            "write_file",
            {
                "path": "export_utf8.py",
                "content": (
                    "def run():\n"
                    "    txt = open('raw.csv', encoding='utf-8').read()\n"
                    "    open('out.csv', 'w', encoding='utf-8').write(txt)\n"
                ),
            },
        )
        assert "AST Hint" not in out_utf8

        out_latin1 = await reg.execute(
            "write_file",
            {
                "path": "export_latin1.py",
                "content": (
                    "from pathlib import Path\n"
                    "def run():\n"
                    "    Path('out.csv').write_text('a,b', encoding='latin-1')\n"
                ),
            },
        )
        assert "[AST Hint: writing text/CSV with legacy or default non-UTF-8 encoding;" in out_latin1

    asyncio.run(_run())
