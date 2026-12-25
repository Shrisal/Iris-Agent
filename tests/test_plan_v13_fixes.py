"""Plan_v13 verification tests: engine-bound /undo, cp1252 encoding, instant prefs, Matcher #6."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.xray import build_workspace_xray_with_preload
from harness.core.engine import HarnessEngine
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.router.models import LLMResponse, ToolCall
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_prepopulated_registry_undo_and_run_command_file_diff(tmp_path: Path) -> None:
    target = tmp_path / "invoice.py"
    orig_bytes = b"def total(a, b):\r\n    return a - b\r\n"
    target.write_bytes(orig_bytes)

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    # Pre-populated ToolRegistry WITHOUT passing checkpoints
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache)

    class _MockMutateRouter:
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
                                "path": "invoice.py",
                                "target": "return a - b",
                                "replacement": "return max(0, a - b)",
                            },
                        ),
                        ToolCall(
                            call_id="c2",
                            name="run_command",
                            arguments={"commands": ["python -c \"open('side_effect.txt','w').write('hi')\""]},
                        ),
                    ],
                    model_id="mock",
                    provider="mock",
                )
            return LLMResponse(content="Done.", model_id="mock", provider="mock")

    engine = HarnessEngine(cfg, _MockMutateRouter(), registry=reg, obs_cache=cache)  # type: ignore[arg-type]

    async def _run() -> None:
        await engine.run_task("Clamp invoice total", run_librarian=False)
        assert b"max(0, a - b)" in target.read_bytes()
        assert (tmp_path / "side_effect.txt").is_file()

        restored = engine.undo_last_turn()
        assert "invoice.py" in restored
        assert "side_effect.txt (deleted)" in restored
        assert target.read_bytes() == orig_bytes
        assert not (tmp_path / "side_effect.txt").exists()

    asyncio.run(_run())


def test_non_utf8_cp1252_badge_header_preview_and_read_files(tmp_path: Path) -> None:
    csv_path = tmp_path / "customers.csv"
    csv_path.write_bytes("id,name,city\r\n1,René,Madrid\r\n".encode("cp1252"))

    xray, _ = build_workspace_xray_with_preload(tmp_path)
    assert "NON-UTF8: CP1252/LATIN-1" in xray
    assert "(hdr: id,name,city)" in xray

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        out = await reg.execute("read_files", {"paths": ["customers.csv"]})
        assert "encoding=cp1252/latin-1" in out
        assert "René" in out

    asyncio.run(_run())


def test_instant_preference_capture_and_must_follow_section(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    store = KnowledgeStore(cfg.db_path)
    cards = BriefingCardManager(store, cfg.cards_dir)
    pitfalls = PitfallLedger(store)
    skills = SkillManager(cfg.skills_dir, cfg.compiled_tools_dir, store=store)
    retriever = KnowledgeRetriever(cards, pitfalls, skills)

    class _NoopRouter:
        async def chat(self, **kwargs: Any) -> LLMResponse:
            return LLMResponse(content="OK.", model_id="mock", provider="mock")

    engine = HarnessEngine(cfg, _NoopRouter(), knowledge_retriever=retriever)  # type: ignore[arg-type]

    async def _run() -> None:
        await engine.run_task(
            "Explain this repo, and remember I always want bullet-point summaries citing file:line.",
            run_librarian=False,
        )
        briefing, _ = retriever.build_briefing(query="explain again", workspace_name=tmp_path.name)
        assert briefing.startswith("[Active User Preferences — Must Follow]")
        assert "bullet-point summaries citing file:line" in briefing

    asyncio.run(_run())
    store.close()


def test_matcher6_ast_func_and_anchor_fuzzy_plus_2miss_unlock(tmp_path: Path) -> None:
    src = (
        "def alpha(x, y):\n"
        "    if x > 0:\n"
        "        z = x + y\n"
        "        return z * 2\n"
        "    return 0\n"
    )
    f = tmp_path / "m.py"
    f.write_text(src, encoding="utf-8")

    big = tmp_path / "big.py"
    big.write_text("\n".join(f"v_{i} = {i}" for i in range(180)) + "\n", encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        # Matcher 6a: unique AST function replacement (interior line slightly altered)
        res_ast = await reg.execute(
            "edit_file",
            {
                "path": "m.py",
                "target": "def alpha(x, y):\n    # paraphrased comment\n    return 0",
                "replacement": "def alpha(x, y):\n    return max(0, x + y)",
            },
        )
        assert res_ast.startswith("Updated m.py")
        assert "ast-func" in res_ast
        assert "return max(0, x + y)" in f.read_text(encoding="utf-8")

        # Matcher 6b: anchor-bounded fuzzy block match (>=3 non-empty lines, >=0.78 similarity)
        f.write_text(
            "def beta(a, b, c):\n"
            "    total = a + b + c\n"
            "    scaled = total * 10\n"
            "    result = scaled - 1\n"
            "    return result\n",
            encoding="utf-8",
        )
        res_fuz = await reg.execute(
            "edit_file",
            {
                "path": "m.py",
                "target": (
                    "    total = a + b + c\n"
                    "    scaled = total * 10\n"
                    "    reslt = scaled - 1\n"
                    "    return result"
                ),
                "replacement": "    return (a + b + c) * 10 - 1",
            },
        )
        assert res_fuz.startswith("Updated m.py")
        assert "anchor-fuzzy" in res_fuz

        # Per-file 2-miss overwrite unlock on 180-line file
        m1 = await reg.execute("edit_file", {"path": "big.py", "target": "NOPE_1", "replacement": "a = 1"})
        assert "Recovery Hint" not in m1
        m2 = await reg.execute("edit_file", {"path": "big.py", "target": "NOPE_2", "replacement": "a = 1"})
        assert "Recovery Hint: 2 consecutive edit_file misses" in m2

        # 180L file now allows write_file without overwrite=True (up to 260L, non-stub)
        new_content = "\n".join(f"w_{i} = {i}" for i in range(182)) + "\n"
        ok = await reg.execute("write_file", {"path": "big.py", "content": new_content})
        assert ok.startswith("Wrote ")

    asyncio.run(_run())
