"""Unit tests for Plan_v26 upgrades: embedded unittest, empty tmpdir cwd, BOM CSV, dup before try, SyntaxError recovery, zero-token metric attach."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

from benchmarks.run_v12_matrix import SUITE_TIMEOUT_SEC, MatrixScore, build_scorecard_v26_markdown
from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.router.models import LLMResponse, ModelInfo, ToolCall
from harness.tools.core_tools import _lint_python_ast, register_core_tools
from harness.tools.registry import ToolRegistry, ToolSpec


def _lint(tmp_path: Path, filename: str, code: str) -> list[str]:
    p = tmp_path / filename
    p.write_text(code, encoding="utf-8")
    return _lint_python_ast(tmp_path, p, code)


def test_app_module_embedded_testcase_or_unittest_main_flagged(tmp_path: Path) -> None:
    app_bad = (
        "import unittest\n"
        "def reconcile():\n    return {}\n"
        "class TestRec(unittest.TestCase):\n"
        "    def test_ok(self):\n        self.assertTrue(True)\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    )
    hints_bad = _lint(tmp_path, "reconcile.py", app_bad)
    assert any("application module, NOT a test file" in h for h in hints_bad), hints_bad

    hints_test = _lint(tmp_path, "test_reconcile.py", app_bad)
    assert not any("application module, NOT a test file" in h for h in hints_test), hints_test


def test_empty_tmpdir_cwd_caught_and_staged_passes(tmp_path: Path) -> None:
    bad = (
        "import subprocess, sys, tempfile, unittest\n"
        "from pathlib import Path\n"
        "class T(unittest.TestCase):\n"
        "    def test_dry(self):\n"
        "        with tempfile.TemporaryDirectory() as tmpdir:\n"
        "            r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'reconcile.py'), '--dry-run'], cwd=tmpdir, capture_output=True, text=True)\n"
        "            self.assertEqual(r.returncode, 0)\n"
    )
    hints_bad = _lint(tmp_path, "test_reconcile.py", bad)
    assert any("without writing any input files" in h for h in hints_bad), hints_bad

    good = (
        "import subprocess, sys, tempfile, unittest\n"
        "from pathlib import Path\n"
        "class T(unittest.TestCase):\n"
        "    def test_dry(self):\n"
        "        with tempfile.TemporaryDirectory() as tmpdir:\n"
        "            (Path(tmpdir) / 'ledger.json').write_text('[]', encoding='utf-8')\n"
        "            r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'reconcile.py'), '--dry-run'], cwd=tmpdir, capture_output=True, text=True)\n"
        "            self.assertEqual(r.returncode, 0)\n"
    )
    hints_good = _lint(tmp_path, "test_reconcile.py", good)
    assert not any("without writing any input files" in h for h in hints_good), hints_good


def test_bom_csv_encoding_and_duplicate_stmt_before_try(tmp_path: Path) -> None:
    etl_bad = (
        "import csv\n"
        "from pathlib import Path\n"
        "def run_etl(csv_path='events.csv'):\n"
        "    ok = bad = 0\n"
        "    with Path(csv_path).open('r', encoding='utf-8', newline='') as f:\n"
        "        for row in csv.DictReader(f):\n"
        "            amt = int(row['amt'])\n"
        "            try:\n"
        "                amt = int(row['amt'])\n"
        "                ok += 1 if amt >= 0 else 0\n"
        "            except ValueError:\n"
        "                bad += 1\n"
        "    return {'valid_rows': ok, 'rejected_rows': bad}\n"
    )
    # Without BOM CSV on disk: BOM warning must NOT fire, duplicate-before-try MUST fire
    hints_nobom = _lint(tmp_path, "etl.py", etl_bad)
    assert not any("UTF-8 BOM" in h for h in hints_nobom), hints_nobom
    assert any("immediately before 'try:'" in h for h in hints_nobom), hints_nobom

    # With BOM CSV on disk: BOM warning MUST fire too
    (tmp_path / "events.csv").write_bytes(b"\xef\xbb\xbfid,amt\n1,10\n")
    hints_bom = _lint(tmp_path, "etl.py", etl_bad)
    assert any("UTF-8 BOM" in h for h in hints_bom), hints_bom

    etl_good = etl_bad.replace("encoding='utf-8'", "encoding='utf-8-sig'").replace(
        "            amt = int(row['amt'])\n            try:\n",
        "            try:\n",
    )
    hints_good = _lint(tmp_path, "etl.py", etl_good)
    assert not any("UTF-8 BOM" in h for h in hints_good), hints_good
    assert not any("immediately before 'try:'" in h for h in hints_good), hints_good


def test_edit_file_syntax_error_returns_fast_recovery(tmp_path: Path) -> None:
    src = tmp_path / "mod.py"
    src.write_text("def f():\n    return 1\n", encoding="utf-8")
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(persist_dir=tmp_path / ".obs"), enable_harness_enhancements=True)
    res = asyncio.run(
        reg.execute(
            "edit_file",
            {"path": "mod.py", "target": "    return 1", "replacement": "    if True:\n    return 2"},
        )
    )
    assert "SyntaxError" in res
    assert "[Fast Recovery:" in res and "overwrite=True" in res


def test_executor_zero_token_metric_attachment() -> None:
    cfg = HarnessConfig(max_executor_turns_per_step=4)
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="run_command",
            description="Run",
            parameters={"type": "object", "properties": {"commands": {"type": "array", "items": {"type": "string"}}}},
            handler=lambda commands: "$ python etl_verify.py\n[exit=0]\nETL_OK valid_rows=128 rejected_rows=7",
            group="core",
            read_only=False,
        )
    )

    class _R:
        def __init__(self) -> None:
            self.n = 0

        async def chat(self, **kwargs) -> LLMResponse:
            self.n += 1
            if self.n == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("c1", "run_command", {"commands": ["python etl_verify.py"]})],
                    model_id="m",
                    provider="p",
                )
            return LLMResponse(
                content="ETL fixed and verified successfully.",
                tool_calls=[],
                model_id="m",
                provider="p",
            )

    ex = DisposableExecutor(cfg, _R(), reg, ObservationFolder(cache=MagicMock()))  # type: ignore[arg-type]
    rc = asyncio.run(
        ex.execute_step(
            PlanStep(
                index=1,
                objective="Fix etl.py, run etl_verify.py, and report the exact valid_rows and rejected_rows counts.",
                acceptance_criteria="ok",
                profile=ProfileName.BUILDER,
            )
        )
    )
    assert rc.turns_used == 3
    assert "valid_rows=128" in rc.summary and "rejected_rows=7" in rc.summary


def test_v26_timeout_and_scorecard_builder() -> None:
    assert SUITE_TIMEOUT_SEC == 540.0
    md = build_scorecard_v26_markdown(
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
    assert "Benchmark Scorecard v26" in md
