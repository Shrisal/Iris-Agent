"""Offline deterministic regression tests for Plan_v22 upgrades."""

from __future__ import annotations

import asyncio
from pathlib import Path

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.router.models import LLMResponse, ToolCall
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def _make_registry(tmp_path: Path) -> ToolRegistry:
    reg = ToolRegistry()
    obs = ObservationCache(persist_dir=tmp_path / ".harness_data" / "obs")
    register_core_tools(reg, tmp_path, obs, sandbox_mode=True, enable_harness_enhancements=True)
    return reg


def test_verifier_anti_tampering_and_primary_id_unused_warning(tmp_path: Path) -> None:
    verifier = tmp_path / "etl_verify.py"
    verifier.write_text("assert True\n", encoding="utf-8")
    etl = tmp_path / "etl.py"
    etl.write_text(
        "def run_etl(rows):\n"
        "    for row in rows:\n"
        "        rid = row['id']\n"
        "    return {'valid_rows': 0}\n",
        encoding="utf-8",
    )
    reg = _make_registry(tmp_path)
    reg.current_objective = "Fix etl.py and run etl_verify.py to generate report.json."  # type: ignore[attr-defined]

    b1 = asyncio.run(reg.execute("write_file", {"path": "etl_verify.py", "content": "pass\n", "overwrite": True}))
    b2 = asyncio.run(reg.execute("edit_file", {"path": "etl_verify.py", "target": "assert True", "replacement": "assert 1"}))
    assert b1.startswith("Blocked (etl_verify.py):"), b1
    assert b2.startswith("Blocked (etl_verify.py):"), b2
    assert verifier.read_text(encoding="utf-8") == "assert True\n"

    # Primary ID local variable (`rid`) stays flagged even if it was already unused in seed etl.py
    etl_res = asyncio.run(
        reg.execute(
            "edit_file",
            {
                "path": "etl.py",
                "target": "return {'valid_rows': 0}",
                "replacement": "return {'valid_rows': 1}",
            },
        )
    )
    assert "local variable 'rid'" in etl_res and "never used" in etl_res, etl_res


def test_seed_test_protected_vs_agent_created_test_fast_recovery(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    seed_test = tests_dir / "test_pipeline.py"
    seed_test.write_text(
        "import unittest\n\n"
        "class TestPipeline(unittest.TestCase):\n"
        "    def test_one(self):\n        self.assertEqual(1, 1)\n"
        "    def test_two(self):\n        self.assertEqual(2, 2)\n",
        encoding="utf-8",
    )
    reg = _make_registry(tmp_path)

    # Seed test remains protected against dropping existing test methods
    drop_res = asyncio.run(
        reg.execute(
            "write_file",
            {
                "path": "tests/test_pipeline.py",
                "content": "import unittest\nclass TestPipeline(unittest.TestCase):\n    def test_one(self):\n        pass\n",
                "overwrite": False,
            },
        )
    )
    assert "would drop existing TestCase class or test methods" in drop_res, drop_res

    # Newly agent-created test_reconcile.py unlocks 1-miss Fast Recovery + full numbered view + clean rewrite
    w1 = asyncio.run(
        reg.execute(
            "write_file",
            {
                "path": "test_reconcile.py",
                "content": (
                    "import unittest\n\n"
                    "class TestReconcile(unittest.TestCase):\n"
                    "    def test_a(self):\n        self.assertEqual(1, 1)\n"
                    "    def test_b(self):\n        self.assertEqual(2, 2)\n"
                ),
            },
        )
    )
    assert w1.startswith("Wrote "), w1
    miss = asyncio.run(
        reg.execute(
            "edit_file",
            {"path": "test_reconcile.py", "target": "NONEXISTENT_LINE", "replacement": "x = 1"},
        )
    )
    assert "Full numbered file" in miss, miss
    assert "[Fast Recovery:" in miss, miss
    rewrite = asyncio.run(
        reg.execute(
            "write_file",
            {
                "path": "test_reconcile.py",
                "content": "import unittest\nclass TestReconcile(unittest.TestCase):\n    def test_a(self):\n        pass\n",
                "overwrite": False,
            },
        )
    )
    assert rewrite.startswith("Wrote "), rewrite


def test_turn1_dropped_native_call_emits_xml_tool_call_fallback(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    calls = [
        LLMResponse(
            content="",
            completion_tokens=256,
            model_id="mock",
            provider="openrouter",
            cost_usd=0.0,
        ),
        LLMResponse(
            content="",
            model_id="mock",
            provider="openrouter",
            cost_usd=0.0,
            tool_calls=[
                ToolCall(
                    call_id="w1",
                    name="write_file",
                    arguments={"path": "pkg_mod.py", "content": "OK = True\n", "overwrite": True},
                )
            ],
        ),
        LLMResponse(content="Done.", model_id="mock", provider="openrouter", cost_usd=0.0),
    ]
    seen_user: list[str] = []

    class _FakeRouter:
        async def chat(self, role, messages, tools=None, max_tokens=1024, temperature=0.2, on_token=None):
            seen_user.append(messages[-1].content)
            return calls.pop(0)

    cfg = HarnessConfig(workspace_dir=tmp_path, max_executor_turns_per_step=6)
    obs = ObservationCache(persist_dir=tmp_path / ".harness_data" / "obs2")
    ex = DisposableExecutor(cfg, _FakeRouter(), reg, ObservationFolder(obs))  # type: ignore[arg-type]
    receipt = asyncio.run(
        ex.execute_step(
            PlanStep(index=1, objective="Add strict mode to pkg_mod.py.", acceptance_criteria="ok", profile=ProfileName.BUILDER)
        )
    )
    assert receipt.turns_used == 3, receipt.turns_used
    assert any("dropped" in m.lower() and "<tool_call>" in m for m in seen_user), seen_user


def test_matrix_v22_pacing_and_suite11_cooldown_reset() -> None:
    src = Path("benchmarks/run_v12_matrix.py").read_text(encoding="utf-8")
    assert "sem_models = asyncio.Semaphore(2)" in src
    assert "inflight_sem = asyncio.Semaphore(2)" in src
    assert "build_scorecard_v22_markdown" in src
    assert src.count(".cooldowns.clear()") >= 6
