"""Unit tests for v0.3.1 live interactive hardening."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import pytest

from harness.cli.app import HarnessApp
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.knowledge.store import KnowledgeStore
from harness.tools.registry import ToolRegistry, ToolSpec


def test_knowledge_store_thread_safety(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "kb.db")
    errors: list[Exception] = []

    def _worker(tid: int) -> None:
        try:
            for i in range(15):
                rid = f"t{tid}:r{i}"
                store.upsert(
                    record_id=rid,
                    kind="card",
                    scope="global",
                    title=f"Title {tid}-{i}",
                    content=f"Content for worker {tid} record {i}",
                )
                store.search(f"worker {tid}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(store.list_by_kind("card")) == 60
    store.close()


def test_tool_registry_disabled_tools_enforced() -> None:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="alpha",
            description="Alpha tool",
            parameters={"type": "object", "properties": {}},
            handler=lambda: "ALPHA_OK",
        )
    )
    reg.register(
        ToolSpec(
            name="beta",
            description="Beta tool",
            parameters={"type": "object", "properties": {}},
            handler=lambda: "BETA_OK",
        )
    )
    reg.disabled_tools.add("alpha")
    names = {sc["function"]["name"] for sc in reg.get_schemas()}
    assert "alpha" not in names and "beta" in names

    async def _run() -> None:
        assert "currently disabled" in await reg.execute("alpha", {})
        assert await reg.execute("beta", {}) == "BETA_OK"

    asyncio.run(_run())


def test_app_plan_refine_tools_and_directives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iris_home = tmp_path / ".iris"
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("IRIS_HOME", str(iris_home))

    app = HarnessApp(workspace_dir=ws, iris_home=iris_home)

    async def _fake_create_plan(user_request: str, knowledge_briefing: str = "", completed_receipts: Any = None):
        return [
            PlanStep(
                index=1,
                objective=f"Implement {user_request}",
                acceptance_criteria="Unit tests pass",
                profile=ProfileName.BUILDER,
            )
        ]

    app.engine.planner.create_plan = _fake_create_plan  # type: ignore[method-assign]

    async def _run() -> None:
        # /plan invokes create_plan and saves markdown to IRIS_HOME/plans
        plan_out = await app.handle_command("/plan add stats command")
        assert "Implement add stats command" in plan_out
        assert "Unit tests pass" in plan_out
        assert list((iris_home / "plans").glob("plan-*.md"))

        # /tools disable actually hides tool from registry and /tools list still shows it
        await app.handle_command("/tools disable run_command")
        assert "run_command" in app.engine.registry.disabled_tools
        tool_list = await app.handle_command("/tools list")
        assert "run_command [disabled]" in tool_list
        assert "currently disabled" in await app.engine.registry.execute("run_command", {"commands": ["echo hi"]})
        await app.handle_command("/tools enable run_command")
        assert "run_command" not in app.engine.registry.disabled_tools

        # /goal + /personality directives attach cleanly in _apply_session_directives
        await app.handle_command("/goal ship clean release")
        await app.handle_command("/personality concise")
        enriched = app._apply_session_directives("Fix the parser")  # noqa: SLF001
        assert "ship clean release" in enriched
        assert "concise" in enriched
        assert "Fix the parser" in enriched

        # /refine invokes librarian.consolidate with correct keyword args
        app.last_user_prompt = "Build demo app"
        app.last_receipts = []
        ref_out = await app.handle_command("/refine")
        assert "Refined knowledge store:" in ref_out

    asyncio.run(_run())


def test_natural_user_preference_extraction_preserves_file_line() -> None:
    from harness.knowledge.librarian import _extract_user_preferences

    msg = (
        "Awesome, works nicely! Quick preference for how you reply to me from now on: "
        "always end your messages with a bulleted Summary: section and cite filename.py:line when referencing code."
    )
    prefs = _extract_user_preferences(msg)
    assert prefs
    joined = " ".join(prefs)
    assert "Summary" in joined
    assert "filename.py:line" in joined

