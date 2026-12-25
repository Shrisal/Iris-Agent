"""Offline regression tests for Plan_v29 (closing the final 2 v28 cells)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from benchmarks.run_v12_matrix import SUITE_TIMEOUT_SEC, MatrixScore, build_scorecard_v29_markdown
from harness.config.settings import HarnessConfig
from harness.context.folder import ObservationCache, ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, Role, ToolCall
from harness.tools.core_tools import _lint_python_ast, register_core_tools
from harness.tools.registry import ToolRegistry


class _ScriptedRouter:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.seen_messages: list[list[ChatMessage]] = []

    async def chat(self, role: Role, messages: list[ChatMessage], **kwargs: Any) -> LLMResponse:
        self.seen_messages.append(list(messages))
        return self._responses.pop(0)


def test_missing_import_in_test_file_emits_ast_bug_and_blocks_finish(tmp_path: Path) -> None:
    """Compact 24B Suite 14: missing `from reconcile import reconcile` triggers import-focused AST Bug Warning."""
    (tmp_path / "reconcile.py").write_text(
        "def reconcile(ledger_path='ledger.json', out_path='summary.json'):\n"
        "    return {'net_cents': 11250, 'refunds_skipped': 2}\n",
        encoding="utf-8",
    )
    bad_test = (
        "import unittest\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    def test_reconcile_refunds_and_null_memos(self):\n"
        "        result = reconcile(ledger_path='ledger.json')\n"
        "        self.assertEqual(result['net_cents'], 11250)\n"
    )
    hints = _lint_python_ast(tmp_path, tmp_path / "test_reconcile.py", bad_test)
    joined = "\n".join(hints)
    assert "[AST Bug Warning: undefined name 'reconcile'" in joined
    assert "import 'reconcile' at the top of the test file" in joined

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data", max_executor_turns_per_step=8)
    obs_cache = ObservationCache(cfg.data_dir / "obs_cache")
    registry = ToolRegistry()
    register_core_tools(registry, tmp_path, obs_cache, sandbox_mode=True)
    folder = ObservationFolder(obs_cache, fold_after_turns=10, fold_min_chars=5000, fold_threshold_tokens=99_000)

    good_test = "from reconcile import reconcile\n" + bad_test
    router = _ScriptedRouter(
        [
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[ToolCall("t1", "write_file", {"path": "test_reconcile.py", "content": bad_test})],
            ),
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[ToolCall("t2", "finish_step", {"summary": "All done."})],
            ),
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[ToolCall("t3", "write_file", {"path": "test_reconcile.py", "content": good_test, "overwrite": True})],
            ),
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[ToolCall("t4", "run_command", {"commands": ["python -m unittest discover -v"]})],
            ),
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[ToolCall("t5", "finish_step", {"summary": "Fixed import and done."})],
            ),
        ]
    )
    executor = DisposableExecutor(cfg, router, registry, folder)  # type: ignore[arg-type]
    step = PlanStep(index=1, profile="builder", objective="Write unit tests", acceptance_criteria="ok")
    receipt = asyncio.run(executor.execute_step(step))
    assert receipt.turns_used == 5
    assert "Blocked finish_step: unresolved [AST Bug Warning]" in router.seen_messages[2][-1].content


def test_regular_undefined_name_also_blocks_finish(tmp_path: Path) -> None:
    """Regular non-test `[AST Warning: undefined name ...]` also blocks premature finish_step."""
    bad_mod = "def run_calc(x):\n    return x + missing_var\n"
    good_mod = "def run_calc(x, missing_var=0):\n    return x + missing_var\n"
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data", max_executor_turns_per_step=8)
    obs_cache = ObservationCache(cfg.data_dir / "obs_cache")
    registry = ToolRegistry()
    register_core_tools(registry, tmp_path, obs_cache, sandbox_mode=True)
    folder = ObservationFolder(obs_cache, fold_after_turns=10, fold_min_chars=5000, fold_threshold_tokens=99_000)

    router = _ScriptedRouter(
        [
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[ToolCall("r1", "write_file", {"path": "calc.py", "content": bad_mod})],
            ),
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[ToolCall("r2", "finish_step", {"summary": "Done"})],
            ),
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[ToolCall("r3", "write_file", {"path": "calc.py", "content": good_mod, "overwrite": True})],
            ),
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[ToolCall("r4", "finish_step", {"summary": "Fixed"})],
            ),
        ]
    )
    executor = DisposableExecutor(cfg, router, registry, folder)  # type: ignore[arg-type]
    step = PlanStep(index=1, profile="builder", objective="Write calc.py", acceptance_criteria="ok")
    receipt = asyncio.run(executor.execute_step(step))
    assert receipt.turns_used == 4
    assert "Blocked finish_step" in router.seen_messages[2][-1].content
    assert "missing_var" in router.seen_messages[2][-1].content


def test_unittest_main_python_c_appends_cli_hint(tmp_path: Path) -> None:
    """Mistral Suite 14: `python -c "import unittest; unittest.main(...)"` appends [Unittest CLI Hint]."""
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data", max_executor_turns_per_step=4)
    obs_cache = ObservationCache(cfg.data_dir / "obs_cache")
    registry = ToolRegistry()
    register_core_tools(registry, tmp_path, obs_cache, sandbox_mode=True)
    folder = ObservationFolder(obs_cache, fold_after_turns=10, fold_min_chars=5000, fold_threshold_tokens=99_000)

    router = _ScriptedRouter(
        [
            LLMResponse(
                content="", model_id="mock/m", provider="mock",
                tool_calls=[
                    ToolCall(
                        "u1",
                        "run_command",
                        {"commands": ["python -c \"import unittest; unittest.main('-v', module='test_reconcile')\""]},
                    )
                ],
            ),
            LLMResponse(
                content="Checked.", model_id="mock/m", provider="mock", tool_calls=[]
            ),
            LLMResponse(
                content="Checked again.", model_id="mock/m", provider="mock", tool_calls=[]
            ),
            LLMResponse(
                content="Done.", model_id="mock/m", provider="mock", tool_calls=[]
            ),
        ]
    )
    executor = DisposableExecutor(cfg, router, registry, folder)  # type: ignore[arg-type]
    step = PlanStep(index=1, profile="builder", objective="Run tests", acceptance_criteria="ok")
    receipt = asyncio.run(executor.execute_step(step))
    out = "\n".join(ev.output for ev in receipt.tool_events)
    assert "[Unittest CLI Hint:" in out
    assert "python -m unittest discover -v" in out


def test_v29_timeout_and_scorecard_builder() -> None:
    assert SUITE_TIMEOUT_SEC == 540.0
    md = build_scorecard_v29_markdown(
        families=[
            (
                "Qwen MoE",
                ModelInfo(
                    model_id="qwen/qwen3-235b-a22b-2507",
                    name="Qwen",
                    prompt_cost=0.1e-6,
                    completion_cost=0.2e-6,
                ),
            )
        ],
        scores=[
            MatrixScore("Qwen MoE", "qwen/qwen3-235b-a22b-2507", "Suite 14", "2T", "AI Harness v1", True, "ok", 1000, 0, 100, 0.0001, 3, 1000.0, 0),
            MatrixScore("Qwen MoE", "qwen/qwen3-235b-a22b-2507", "Suite 14", "2T", "Hermes Baseline", False, "fail", 2000, 0, 200, 0.0002, 5, 2000.0, 0),
        ],
        gate_ok=True,
        total_spend=0.0003,
        elapsed_s=3.0,
    )
    assert "Benchmark Scorecard v29" in md
