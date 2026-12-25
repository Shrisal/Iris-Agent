"""Phase 5 verification: Async Librarian failure-to-pitfall mining & Skill Graduation."""

from __future__ import annotations

import asyncio
from pathlib import Path

from harness.core.executor import StepReceipt, ToolEvent
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import Librarian
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.tools.compiled import CompiledToolRunner
from harness.tools.registry import ToolRegistry


def test_librarian_mines_pitfall_and_facts(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    cards = BriefingCardManager(store, tmp_path / "cards")
    pitfalls = PitfallLedger(store)
    skills = SkillManager(tmp_path / "skills", tmp_path / "compiled", store=store)
    librarian = Librarian(store, cards, pitfalls, skills)

    receipt = StepReceipt(
        step_index=1,
        profile="builder",
        objective="Check git status",
        summary="Checked status after fixing PowerShell syntax.",
        facts_learned=["Workspace uses Python 3.13 virtual environment at .venv"],
        tool_events=[
            ToolEvent(
                tool_name="run_command",
                arguments={"commands": ["echo a && echo b"]},
                output="[exit=1]\nThe token '&&' is not a valid statement separator",
                failed=True,
            ),
            ToolEvent(
                tool_name="run_command",
                arguments={"commands": ["echo a; echo b"]},
                output="[exit=0]\na\nb",
                failed=False,
            ),
        ],
    )

    report = librarian.consolidate(
        user_request="Check git status",
        receipts=[receipt],
        workspace_name="demo",
    )
    assert report["facts_saved"] >= 1
    assert report["pitfalls_saved"] == 1

    # On next session, Pitfall Ledger matches the trap automatically!
    matches = pitfalls.match("run_command echo a && echo b", scopes={"workspace:demo"})
    assert len(matches) >= 1
    assert "echo a; echo b" in matches[0].content
    store.close()


def test_skill_graduation_to_callable_compiled_tool(tmp_path: Path) -> None:
    skills = SkillManager(tmp_path / "skills", tmp_path / "compiled")
    skills.save_skill(
        name="greet_user",
        description="Return a formatted greeting",
        body="# Greet User\nUse JSON arg name.",
    )
    ct = skills.graduate_to_tool(
        skill_name="greet_user",
        description="Greet a user by name in one tool call",
        python_script_body=(
            "import json, sys\n"
            "args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}\n"
            "print(f\"HELLO:{args.get('name', 'world')}\")\n"
        ),
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    )
    assert ct.script_path.is_file()

    runner = CompiledToolRunner(tmp_path / "compiled", tmp_path)
    reg = ToolRegistry()
    loaded = runner.load_all(reg, group="compiled")
    assert len(loaded) == 1

    async def _run() -> None:
        reg.mount_group("compiled")
        out = await reg.execute("greet_user", {"name": "AI Harness"})
        assert out == "HELLO:AI Harness"

    asyncio.run(_run())
