"""Plan_v9 verification tests for all four v8 regression fixes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.context.xray import build_workspace_xray_with_preload
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.router.models import LLMResponse, ToolCall
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_xray_priority_order_on_45_file_repo(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "legacy").mkdir()
    (tmp_path / "tests").mkdir()

    for i in range(32):
        name = "worker.py" if i == 31 else f"mod_{i:02d}.py"
        (tmp_path / "pkg" / name).write_text(
            f"def func_{i}():\n    return {i}\n",
            encoding="utf-8",
        )
    for i in range(10):
        (tmp_path / "legacy" / f"old_{i:02d}.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_core.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "service.log").write_text(
        "INFO booting\nERROR: pkg/worker.py failed with KeyError\n",
        encoding="utf-8",
    )

    xray, _ = build_workspace_xray_with_preload(tmp_path)
    idx_test = xray.find('[Test cmd: python -m unittest discover -s tests -p "test_*.py"]')
    idx_anom = xray.find("[Log Anomaly Index]")
    idx_worker = xray.find("pkg/worker.py")
    idx_mod0 = xray.find("pkg/mod_00.py")

    assert idx_test != -1
    assert idx_anom != -1
    assert idx_test < idx_anom
    assert idx_worker != -1 and idx_mod0 != -1
    assert idx_anom < idx_worker < idx_mod0
    assert "ERROR: pkg/worker.py failed with KeyError" in xray
    assert "legacy/ (10 decoy files omitted)" in xray
    assert "tests/ (1 test file(s): tests/test_core.py)" in xray


def test_xray_hot_file_preload_unnumbered_and_edit_line_prefix_strip(tmp_path: Path) -> None:
    app = tmp_path / "app.py"
    app.write_text("def foo():\n    return 1\n", encoding="utf-8")

    xray, preloaded = build_workspace_xray_with_preload(tmp_path)
    assert "[Hot-File Preload]" in xray
    assert "1: def foo():" not in xray
    assert "def foo():\n    return 1" in xray
    assert preloaded == [app.resolve()]

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        res = await reg.execute(
            "edit_file",
            {
                "path": "app.py",
                "target": "1: def foo():\n2:     return 1",
                "replacement": "1: def foo():\n2:     return 2",
            },
        )
        assert "Updated app.py" in res
        assert "line-prefix" in res
        assert app.read_text(encoding="utf-8") == "def foo():\n    return 2\n"

    asyncio.run(_run())


def test_write_file_v9_guard_allows_140l_blocks_stub_and_over_140l(tmp_path: Path) -> None:
    mid = tmp_path / "mid.py"
    mid.write_text("\n".join(f"x_{i} = {i}" for i in range(80)) + "\n", encoding="utf-8")
    huge = tmp_path / "huge.py"
    huge.write_text("\n".join(f"y_{i} = {i}" for i in range(150)) + "\n", encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        # 80L -> 10L stub (>50% shrink) blocked without overwrite=True
        stub_res = await reg.execute(
            "write_file",
            {"path": "mid.py", "content": "\n".join(f"s_{i} = {i}" for i in range(10)) + "\n"},
        )
        assert "already exists" in stub_res and ">50% reduction" in stub_res
        assert len(mid.read_text(encoding="utf-8").splitlines()) == 80

        # 80L -> 85L valid Python allowed without overwrite=True
        ok_res = await reg.execute(
            "write_file",
            {"path": "mid.py", "content": "\n".join(f"x_{i} = {i}" for i in range(85)) + "\n"},
        )
        assert "Wrote" in ok_res
        assert len(mid.read_text(encoding="utf-8").splitlines()) == 85

        # 150L (>140L) blocked unless overwrite=True
        blocked_huge = await reg.execute("write_file", {"path": "huge.py", "content": "z = 1\n"})
        assert "already exists" in blocked_huge and "> 140" in blocked_huge
        assert len(huge.read_text(encoding="utf-8").splitlines()) == 150

        ok_huge = await reg.execute(
            "write_file", {"path": "huge.py", "content": "z = 1\n", "overwrite": True}
        )
        assert "Wrote" in ok_huge

    asyncio.run(_run())


class _TwoTurnMockRouter:
    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        call_id="c1",
                        name="edit_file",
                        arguments={
                            "path": "target.py",
                            "target": "NON_EXISTENT_LINE",
                            "replacement": "x = 2",
                        },
                    ),
                    ToolCall(
                        call_id="c2",
                        name="run_command",
                        arguments={
                            "commands": [
                                "python -c \"open('should_not_exist.txt','w').write('boom')\""
                            ]
                        },
                    ),
                ],
                model_id="mock",
                provider="mock",
                prompt_tokens=10,
                completion_tokens=10,
            )
        return LLMResponse(
            content="Done.",
            tool_calls=[],
            model_id="mock",
            provider="mock",
            prompt_tokens=10,
            completion_tokens=5,
        )


def test_same_turn_run_command_short_circuits_after_edit_failure(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text("x = 1\n", encoding="utf-8")
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache)
    executor = DisposableExecutor(cfg, _TwoTurnMockRouter(), reg, folder)  # type: ignore[arg-type]

    async def _run() -> None:
        step = PlanStep(
            index=1,
            profile="builder",
            objective="Patch and verify",
            acceptance_criteria="edit_file failure short-circuits run_command",
        )
        receipt = await executor.execute_step(step)
        assert len(receipt.tool_events) == 2
        assert receipt.tool_events[0].tool_name == "edit_file"
        assert receipt.tool_events[0].failed is True
        assert receipt.tool_events[1].tool_name == "run_command"
        assert receipt.tool_events[1].failed is False
        assert "Skipped run_command" in receipt.tool_events[1].output
        assert not (tmp_path / "should_not_exist.txt").exists()

    asyncio.run(_run())


def test_librarian_preserves_full_web_ref_on_warm_local_py(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    store = KnowledgeStore(cfg.db_path)
    cards = BriefingCardManager(store, cfg.cards_dir)
    pitfalls = PitfallLedger(store)
    skills = SkillManager(cfg.skills_dir, cfg.compiled_tools_dir, store=store)
    retriever = KnowledgeRetriever(cards, pitfalls, skills)

    # 650-char normative specification string
    lines = [
        f"- Rule {i}: Signature header MUST match HMAC-SHA256 hex digest with ttl<=300s."
        for i in range(10)
    ]
    full_spec = "\n".join(lines)[:650]
    assert len(full_spec) == 650
    cards.upsert_card(
        scope="workspace:demo",
        title="web_ref",
        content=full_spec,
        confidence=0.9,
    )

    briefing, _ = retriever.build_briefing(
        query="extend sig_v2.py",
        workspace_name="demo",
        has_local_py=True,
    )
    assert full_spec in briefing
    store.close()
