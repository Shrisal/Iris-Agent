"""Plan_v4 verification: Workspace X-Ray, smart log/code windowing, threshold folding, deterministic Librarian."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.context.xray import build_workspace_xray
from harness.core.executor import StepReceipt, ToolEvent
from harness.core.triage import ExecutionPath, triage_request
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever, Librarian
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.router.models import ChatMessage
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_workspace_xray_and_speed(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "ingest.py").write_text("def ingest_batch(rows):\n    return rows\n", encoding="utf-8")
    log_lines = [f"2026-12-22 INFO line {i}" for i in range(1, 500)]
    log_lines[321] = "2026-12-22 ERROR [pkg.ingest] negative amount detected"
    (tmp_path / "app.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    xray = build_workspace_xray(tmp_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert "pkg/ingest.py" in xray
    assert "ingest_batch" in xray
    assert "Log Anomaly Index" in xray
    assert "app.log:322:" in xray
    assert "negative amount detected" in xray
    assert elapsed_ms < 200.0


def test_smart_windowing_and_batched_edit(tmp_path: Path) -> None:
    log_lines = [f"2026-12-22 DEBUG row {i}" for i in range(1, 601)]
    log_lines[410] = "2026-12-22 ERROR boom at row 411"
    (tmp_path / "big.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    py_lines = [f"x_{i} = {i}" for i in range(1, 420)]
    py_lines[300] = "def buried_helper():"
    (tmp_path / "big.py").write_text("\n".join(py_lines) + "\n", encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        log_out = await reg.execute("read_files", {"paths": ["big.log"]})
        assert "Diagnostic Digest" in log_out
        assert "boom at row 411" in log_out
        assert len(log_out) < 3_500  # Dramatically smaller than 600 full lines

        py_out = await reg.execute("read_files", {"paths": ["big.py"]})
        assert "Windowed code view" in py_out
        assert "301: def buried_helper():" in py_out

        # Batched parallel write_file calls create multiple files cleanly
        w1 = await reg.execute("write_file", {"path": "f1.txt", "content": "one"})
        w2 = await reg.execute("write_file", {"path": "f2.txt", "content": "two"})
        assert "f1.txt" in w1 and "f2.txt" in w2
        assert (tmp_path / "f1.txt").read_text(encoding="utf-8") == "one"
        assert (tmp_path / "f2.txt").read_text(encoding="utf-8") == "two"

    asyncio.run(_run())


def test_threshold_folding_preserves_prefix_cache() -> None:
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache, fold_after_turns=2, fold_min_chars=200, fold_threshold_tokens=6_000)
    medium = "A" * 1_600  # ~400 tokens, well below 6,000 threshold

    msgs = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="u"),
        ChatMessage(role="assistant", content="a1"),
        ChatMessage(role="tool", name="read_files", tool_call_id="c1", content=medium),
        ChatMessage(role="assistant", content="a2"),
        ChatMessage(role="assistant", content="a3"),
    ]
    out, saved = folder.fold_messages(msgs)
    assert saved == 0
    assert out[3].content == medium  # Unmutated below threshold!

    # Now push total tokens over 6,000 -> triggers batch fold!
    huge = "B" * 26_000
    msgs[3] = ChatMessage(role="tool", name="read_files", tool_call_id="c1", content=huge)
    out2, saved2 = folder.fold_messages(msgs)
    assert saved2 > 5_000
    assert out2[3].content.startswith("[Folded obs_001")


def test_deterministic_triage_and_librarian_mining(tmp_path: Path) -> None:
    # Single-goal tasks now default to cohesive FAST path
    assert triage_request("Diagnose why the test suite is failing using app.log and fix the root cause") == ExecutionPath.FAST
    # 3+ enumerated deliverables escalate to PLANNED
    assert triage_request("1. Build API\n2. Build UI\n3. Write deploy scripts") == ExecutionPath.PLANNED

    store = KnowledgeStore(tmp_path / "knowledge.db")
    cards = BriefingCardManager(store, tmp_path / "cards")
    pitfalls = PitfallLedger(store)
    skills = SkillManager(tmp_path / "skills", tmp_path / "compiled", store=store)
    librarian = Librarian(store, cards, pitfalls, skills)
    retriever = KnowledgeRetriever(cards, pitfalls, skills)

    receipt = StepReceipt(
        step_index=1,
        profile="builder",
        objective="Fix and verify",
        summary="All done, count=40",
        tool_events=[
            ToolEvent("edit_file", {"path": "pkg/app.py", "target": "pass", "replacement": "return 1"}, "Updated pkg/app.py", False),
            ToolEvent("web_fetch", {"url": "https://example.com/spec"}, "<untrusted_web_content>SemVer requires major.minor.patch non-negative integers.</untrusted_web_content>", False),
            ToolEvent("run_command", {"commands": ["python check_runner.py"]}, "[exit=2]\nRUNNER_ERROR: missing flags", True),
            ToolEvent("run_command", {"commands": ["python check_runner.py --mode=strict-v2 --manifest=targets.cfg"]}, "[exit=0]\nALL_TARGETS_OK count=40", False),
        ],
    )
    librarian.consolidate(user_request="Verify workspace", receipts=[receipt], workspace_name="demo_ws")

    # Even a generic follow-up query gets architecture card, web_ref card, AND verified command recipe!
    briefing, _ = retriever.build_briefing(query="run the workspace check tool again", workspace_name="demo_ws")
    assert "architecture" in briefing
    assert "pkg/app.py" in briefing
    assert "web_ref" in briefing
    assert "SemVer" in briefing
    assert "--mode=strict-v2 --manifest=targets.cfg" in briefing
    store.close()
