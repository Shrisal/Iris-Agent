"""Plan_v17 verification tests covering all 5 architectural upgrades."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from benchmarks.run_v12_matrix import (
    FAMILY_AGENT_CAPS_USD,
    MATRIX_CAP_USD,
    MatrixScore,
    _SUITE14_PROMPTS,
    build_scorecard_v17_markdown,
)
from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import PROFILES, ProfileName
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.router.models import LLMResponse, ModelInfo, ToolCall
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_edit_file_duplicate_def_auto_heal_and_atomic_shadowing_rollback(tmp_path: Path) -> None:
    etl = tmp_path / "etl.py"
    etl.write_text(
        "import csv\n\n"
        "def run_etl(path):\n"
        "    return {'valid': 0}\n",
        encoding="utf-8",
    )

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run() -> None:
        # 1. Exact Mistral Suite 8 prefix-target edit: auto-heals so ONLY ONE `def run_etl` exists!
        out = await reg.execute(
            "edit_file",
            {
                "path": "etl.py",
                "target": "import csv",
                "replacement": (
                    "import csv\n"
                    "from pathlib import Path\n\n"
                    "def run_etl(path):\n"
                    "    return {'valid_rows': 128}\n"
                ),
            },
        )
        assert out.startswith("Updated etl.py")
        assert "auto-heal-dup" in out
        healed = etl.read_text(encoding="utf-8")
        ast.parse(healed)
        assert healed.count("def run_etl") == 1
        ns: dict[str, Any] = {}
        exec(healed, ns)
        assert ns["run_etl"]("events.csv") == {"valid_rows": 128}

        # 2. Unhealable duplicate (another distinct top-level def sits between ce and orig_node) -> Hard Atomic Rollback!
        multi = tmp_path / "multi.py"
        orig_multi = (
            "import csv\n\n"
            "def keep_helper():\n"
            "    return 42\n\n"
            "def run_etl(path):\n"
            "    return {'valid': 0}\n"
        )
        multi.write_text(orig_multi, encoding="utf-8")
        rollback_out = await reg.execute(
            "edit_file",
            {
                "path": "multi.py",
                "target": "import csv",
                "replacement": (
                    "import csv\n\n"
                    "def run_etl(path):\n"
                    "    return {'valid_rows': 128}\n"
                ),
            },
        )
        assert rollback_out.startswith("Atomic rollback (multi.py):")
        assert "duplicate shadowed definition(s) (run_etl)" in rollback_out
        assert "ZERO changes written" in rollback_out
        assert multi.read_text(encoding="utf-8") == orig_multi

        # 3. Appending a duplicate method inside a class -> Hard Atomic Rollback!
        cls_f = tmp_path / "svc.py"
        orig_cls = "class Service:\n    def handle(self):\n        return 1\n"
        cls_f.write_text(orig_cls, encoding="utf-8")
        cls_rb = await reg.execute(
            "edit_file",
            {
                "path": "svc.py",
                "target": "        return 1",
                "replacement": "        return 1\n\n    def handle(self):\n        return 2",
            },
        )
        assert cls_rb.startswith("Atomic rollback (svc.py):")
        assert "Service.handle" in cls_rb
        assert cls_f.read_text(encoding="utf-8") == orig_cls

    asyncio.run(_run())


def test_entrypoint_guard_typo_hard_blocker(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run() -> None:
        # 1. Mistral Suite 12 typo `'__main'` blocked on write_file before touching disk
        for bad_guard in ("__main", "main__", "main", "_main_"):
            res = await reg.execute(
                "write_file",
                {
                    "path": "export_customers.py",
                    "content": (
                        "def export_csv():\n    return 1\n\n"
                        f"if __name__ == '{bad_guard}':\n    export_csv()\n"
                    ),
                },
            )
            assert "Error: Python entrypoint typo in 'export_customers.py'" in res
            assert "instead of `'__main__'`" in res
            assert not (tmp_path / "export_customers.py").exists()

        # 2. Valid `'__main__'` succeeds
        ok = await reg.execute(
            "write_file",
            {
                "path": "export_customers.py",
                "content": "def export_csv():\n    return 1\n\nif __name__ == '__main__':\n    export_csv()\n",
            },
        )
        assert ok.startswith("Wrote ")
        assert (tmp_path / "export_customers.py").is_file()

        # 3. Introducing `'__main'` via edit_file is also blocked without modifying disk!
        before = (tmp_path / "export_customers.py").read_text(encoding="utf-8")
        bad_edit = await reg.execute(
            "edit_file",
            {
                "path": "export_customers.py",
                "target": "if __name__ == '__main__':",
                "replacement": "if __name__ == '__main':",
            },
        )
        assert "Error: Python entrypoint typo" in bad_edit
        assert (tmp_path / "export_customers.py").read_text(encoding="utf-8") == before

    asyncio.run(_run())


def test_lexical_undefined_name_warning_and_zero_false_positives(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run() -> None:
        # 1. Exact Llama Suite 2 Warm bug: uses `strict` without adding `strict` parameter!
        out_bug = await reg.execute(
            "write_file",
            {
                "path": "ingest.py",
                "content": (
                    "def ingest_batch(raw_records):\n"
                    "    if strict:\n"
                    "        return []\n"
                    "    return raw_records\n"
                ),
            },
        )
        assert (
            "[AST Warning: undefined name 'strict' in 'ingest_batch' (line 2) — will raise NameError at runtime; "
            "add 'strict' to 'ingest_batch(...)' parameters or define it before use]"
        ) in out_bug

        # 2. Complex valid Python (comprehensions, walrus, closures, lambdas, builtins, globals, except as, future annotations)
        valid_src = (
            "from __future__ import annotations\n"
            "import math\n\n"
            "if True:\n"
            "    MOD_FACTOR = 2\n\n"
            "def outer(items: list[list[str]], *, scale: int = 1) -> ForwardResult:\n"
            "    flat = [cell.strip() for row in items for cell in row if cell.strip()]\n"
            "    nums = [(last_v := len(s)) for s in flat]\n"
            "    mapper = lambda x: x * MOD_FACTOR * scale + int(math.pi)\n"
            "    def inner(offset: int) -> int:\n"
            "        try:\n"
            "            return sum(mapper(n) + offset for n in nums) + (last_v if nums else 0)\n"
            "        except ValueError as exc:\n"
            "            raise RuntimeError(str(exc)) from exc\n"
            "    return inner(len(__name__))\n"
        )
        out_valid = await reg.execute("write_file", {"path": "clean_scopes.py", "content": valid_src})
        assert "undefined name" not in out_valid

        # 3. Star-import module bails out with zero false positives
        out_star = await reg.execute(
            "write_file",
            {"path": "star_mod.py", "content": "from math import *\ndef f(x):\n    return cos(x)\n"},
        )
        assert "undefined name" not in out_star

    asyncio.run(_run())


def test_unittest_bare_function_discovery_warning(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run() -> None:
        # 1. Bare pytest-style `def test_*` without TestCase in unittest workspace -> warns!
        out_bare = await reg.execute(
            "write_file",
            {
                "path": "test_reconcile.py",
                "content": "from reconcile import reconcile\n\ndef test_refunds():\n    assert True\n",
            },
        )
        assert (
            "[AST Bug Warning: top-level 'def test_...' functions outside a 'unittest.TestCase' subclass "
            "are ignored by 'python -m unittest discover' (Ran 0 tests, exit=5);"
        ) in out_bare

        # 2. Wrapped inside `class TestReconcile(unittest.TestCase):` -> zero warning!
        out_cls = await reg.execute(
            "write_file",
            {
                "path": "test_reconcile_cls.py",
                "content": (
                    "import unittest\n\n"
                    "class TestReconcile(unittest.TestCase):\n"
                    "    def test_refunds(self):\n"
                    "        self.assertTrue(True)\n"
                ),
            },
        )
        assert "unittest.TestCase" not in out_cls

        # 3. If workspace has `pytest.ini`, bare `def test_*` does NOT warn
        (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        out_pt = await reg.execute(
            "write_file",
            {"path": "test_with_pytest.py", "content": "def test_ok():\n    assert 1 == 1\n"},
        )
        assert "AST Bug Warning" not in out_pt and "AST Warning" not in out_pt

    asyncio.run(_run())


def test_rfc4180_csv_anti_mangling_and_csv_writer_warning(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    expected_csv_warn = (
        "[AST Bug Warning: never replace commas with semicolons or join CSV columns manually with f-strings "
        "(breaks fields like 'London, UK' or 'José, García'); import csv and pass raw stripped strings "
        "to csv.writer(f, lineterminator='\\n').writerow([...]) with encoding='utf-8', "
        "and write both the header row (e.g. ['id', 'name', 'city']) and exact summary/footer row columns (e.g. ['TOTAL', '', total])]"
    )

    async def _run() -> None:
        # 1. Qwen Suite 12 anti-pattern: imports csv, but mangles commas with `.replace(',', ';')`!
        out_mangle = await reg.execute(
            "write_file",
            {
                "path": "export_mangle.py",
                "content": (
                    "import csv\n"
                    "def export_csv(rows):\n"
                    "    with open('customers.csv', 'w', encoding='utf-8', newline='') as f:\n"
                    "        w = csv.writer(f, lineterminator='\\n')\n"
                    "        for r in rows:\n"
                    "            w.writerow([r['id'], r['name'].replace(',', ';'), r['city']])\n"
                ),
            },
        )
        assert expected_csv_warn in out_mangle

        # 2. Llama Suite 12 anti-pattern: manual f-string CSV write without `import csv`!
        out_manual = await reg.execute(
            "write_file",
            {
                "path": "export_manual.py",
                "content": (
                    "from pathlib import Path\n"
                    "def export_csv(rows):\n"
                    "    lines = [f\"{r['id']},{r['name']},{r['city']}\" for r in rows]\n"
                    "    Path('customers.csv').write_text('\\n'.join(lines), encoding='utf-8')\n"
                ),
            },
        )
        assert expected_csv_warn in out_manual

        # 3. Clean RFC-4180 `csv.writer` with UTF-8 and raw stripped strings -> ZERO warnings!
        out_clean = await reg.execute(
            "write_file",
            {
                "path": "export_clean.py",
                "content": (
                    "import csv\n"
                    "def export_csv(rows):\n"
                    "    with open('customers.csv', 'w', encoding='utf-8', newline='') as f:\n"
                    "        w = csv.writer(f, lineterminator='\\n')\n"
                    "        for r in rows:\n"
                    "            w.writerow([r['id'], r['name'].strip(), r['city'].strip()])\n"
                ),
            },
        )
        assert "AST Bug Warning" not in out_clean
        assert "AST Warning" not in out_clean
        assert "AST Hint" not in out_clean

    asyncio.run(_run())


def test_turn2_unresolved_failure_forfeit_guard(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache)

    # 1. Turn 1 fails run_command -> Turn 2 plain text nudged once -> Turn 3 fixes & passes [exit=0] -> Turn 4 finishes!
    class _FailThenRecoverRouter:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_nudge = False

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            msgs = kwargs["messages"]
            if any("Your previous tool call or verification failed" in m.content for m in msgs):
                self.saw_nudge = True
            if self.calls == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("c1", "run_command", {"commands": ["python -c \"import sys; sys.exit(2)\""]})],
                    model_id="m",
                    provider="m",
                )
            if self.calls == 2:
                # Premature Turn-2 plain-text forfeit after failure!
                return LLMResponse(content="I think I need flags.", tool_calls=[], model_id="m", provider="m")
            if self.calls == 3:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("c2", "run_command", {"commands": ["python -c \"print('ETL_OK')\""]})],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(content="Verified ETL_OK.", tool_calls=[], model_id="m", provider="m")

    # 2. Passing Turn 1 [exit=0] -> Turn 2 plain text finishes immediately with ZERO nudges!
    class _PassThenFinishRouter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("c1", "run_command", {"commands": ["python -c \"print('OK')\""]})],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(content="All tests passed.", tool_calls=[], model_id="m", provider="m")

    async def _run() -> None:
        r1 = _FailThenRecoverRouter()
        ex1 = DisposableExecutor(cfg, r1, reg, folder)  # type: ignore[arg-type]
        rc1 = await ex1.execute_step(PlanStep(index=1, profile="builder", objective="Verify etl", acceptance_criteria="ok"))
        assert r1.saw_nudge is True
        assert r1.calls == 4
        assert rc1.summary == "Verified ETL_OK."

        r2 = _PassThenFinishRouter()
        ex2 = DisposableExecutor(cfg, r2, reg, folder)  # type: ignore[arg-type]
        rc2 = await ex2.execute_step(PlanStep(index=1, profile="builder", objective="Verify etl", acceptance_criteria="ok"))
        assert r2.calls == 2
        assert rc2.turns_used == 2
        assert rc2.summary == "All tests passed."

    asyncio.run(_run())


def test_identical_command_stagnation_breaker(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache)

    class _RepeatCmdRouter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls in (1, 2):
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall(f"c{self.calls}", "run_command", {"commands": ["python -c \"print('SAME_OUT')\""]})],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(content="Done.", tool_calls=[], model_id="m", provider="m")

    async def _run() -> None:
        router = _RepeatCmdRouter()
        ex = DisposableExecutor(cfg, router, reg, folder)  # type: ignore[arg-type]
        rc = await ex.execute_step(PlanStep(index=1, profile="builder", objective="Run check", acceptance_criteria="ok"))
        assert len(rc.tool_events) == 2
        assert "[Stagnation Hint:" not in rc.tool_events[0].output
        assert (
            "[Stagnation Hint: this exact command produced the identical output twice—do NOT repeat it unchanged;"
        ) in rc.tool_events[1].output

    asyncio.run(_run())


def test_file_line_preference_format_cue_and_v17_matrix_config(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "kb.db")
    cards = BriefingCardManager(store, tmp_path / "cards")
    retriever = KnowledgeRetriever(
        cards,
        PitfallLedger(store),
        SkillManager(tmp_path / "skills", tmp_path / "compiled", store=store),
    )
    cards.upsert_card(
        scope="global",
        title="user_preferences",
        content="- remember I always want bullet-point summaries citing file:line",
        confidence=0.95,
    )
    briefing, _ = retriever.build_briefing(query="Give me a quick summary of invoice.py", workspace_name="s11")
    assert "[Active User Preferences — Must Follow]" in briefing
    assert "(Format example: - concise point citing filename.py:12)" in briefing
    store.close()

    # Check Builder profile directive
    b_dir = PROFILES[ProfileName.BUILDER].system_directive
    assert "Verify modified scripts and CLI flags (such as --dry-run) by running the target script directly" in b_dir
    assert "do not add unrequested wall-clock TTL checks when no `now` parameter is specified" in b_dir

    # Check Suite 14 Turn 1 clarified wording & matrix budget caps
    assert "including REFUNDED orders in net_cents instead of skipping them" in _SUITE14_PROMPTS[0]
    assert MATRIX_CAP_USD == 0.36
    assert FAMILY_AGENT_CAPS_USD == {
        "Compact 24B-32B": 0.024,
        "Qwen MoE": 0.032,
        "Meta Llama": 0.036,
        "DeepSeek": 0.092,
    }

    mod = ModelInfo(
        model_id="qwen/qwen3-235b-a22b-2507",
        name="Qwen",
        prompt_cost=0.07e-6,
        completion_cost=0.44e-6,
        request_cost=0.0,
        image_cost=0.0,
    )
    md = build_scorecard_v17_markdown(
        families=[("Qwen MoE", mod)],
        scores=[
            MatrixScore("Qwen MoE", mod.model_id, "S14", "2-Turn + --dry-run", "AI Harness v1", True, "ok", 5_000, 2_000, 300, 0.001, 4, 900.0, 0),
            MatrixScore("Qwen MoE", mod.model_id, "S14", "2-Turn + --dry-run", "Hermes Baseline", False, "fail", 12_000, 0, 500, 0.003, 6, 1800.0, 2),
        ],
        gate_ok=True,
        total_spend=0.004,
        elapsed_s=5.0,
    )
    assert "# Benchmark Scorecard v18" in md
    assert "(`$0.36` outer cap)" in md


def test_v17_backup_manifest_integrity() -> None:
    root = Path(__file__).resolve().parent.parent
    backup_dir = root / "backups" / "v17_cross_model_dominance_24of36"
    manifest_path = backup_dir / "MANIFEST.json"
    if not manifest_path.is_file():
        import pytest
        pytest.skip("Optional local backup archive not present in public checkout")
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["backup_name"] == "v17_cross_model_dominance_24of36"
    assert manifest["v17_metrics"]["ours_pass_rate"] == "24/36"
    assert manifest["v17_metrics"]["hermes_pass_rate"] == "9/36"
    assert manifest["secrets_excluded"] is True
    assert manifest["file_count"] == len(manifest["files"])
    for entry in manifest["files"]:
        rel = entry["path"]
        assert ".env" not in rel.lower()
        assert not rel.lower().startswith("envs/")
        fp = backup_dir / rel
        assert fp.is_file(), f"Missing backup file: {rel}"
        raw = fp.read_bytes()
        assert len(raw) == entry["bytes"]
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
