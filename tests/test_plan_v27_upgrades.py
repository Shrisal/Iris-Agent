"""Unit tests for Plan_v27 upgrades: unrecognized argparse flags, non-zero returncode assert, CLI exit hint, 3x zero-edit streak."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

from benchmarks.run_v12_matrix import MatrixScore, build_scorecard_v27_markdown
from harness.config.settings import HarnessConfig
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.router.models import LLMResponse, ModelInfo, ToolCall
from harness.tools.core_tools import _lint_python_ast
from harness.tools.registry import ToolRegistry, ToolSpec


def _lint(tmp_path: Path, filename: str, code: str) -> list[str]:
    p = tmp_path / filename
    p.write_text(code, encoding="utf-8")
    return _lint_python_ast(tmp_path, p, code)


def test_unrecognized_argparse_flag_and_nonzero_returncode_caught(tmp_path: Path) -> None:
    (tmp_path / "reconcile.py").write_text(
        "import argparse\n"
        "def reconcile(dry_run=False):\n    return {}\n"
        "if __name__ == '__main__':\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--dry-run', action='store_true')\n"
        "    args = parser.parse_args()\n"
        "    reconcile(dry_run=args.dry_run)\n",
        encoding="utf-8",
    )
    bad_flag = (
        "import subprocess, sys, tempfile, unittest\n"
        "from pathlib import Path\n"
        "class T(unittest.TestCase):\n"
        "    def test_dry(self):\n"
        "        with tempfile.TemporaryDirectory() as tmpdir:\n"
        "            lp = Path(tmpdir) / 'ledger.json'\n"
        "            lp.write_text('[]', encoding='utf-8')\n"
        "            r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'reconcile.py'), '--dry-run', f'--ledger-path={lp}'], cwd=tmpdir, capture_output=True, text=True)\n"
        "            self.assertEqual(r.returncode, 0)\n"
    )
    hints_flag = _lint(tmp_path, "test_reconcile.py", bad_flag)
    assert any("unrecognized CLI flag '--ledger-path'" in h for h in hints_flag), hints_flag

    bad_rc = (
        "import subprocess, sys, tempfile, unittest\n"
        "from pathlib import Path\n"
        "class T(unittest.TestCase):\n"
        "    def test_dry(self):\n"
        "        with tempfile.TemporaryDirectory() as tmpdir:\n"
        "            (Path(tmpdir) / 'ledger.json').write_text('[]', encoding='utf-8')\n"
        "            r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'reconcile.py'), '--dry-run'], cwd=tmpdir, capture_output=True, text=True)\n"
        "            self.assertEqual(r.returncode, 2)\n"
        "            self.assertIn('net_cents=1000 refunds_skipped=1', r.stdout)\n"
    )
    hints_rc = _lint(tmp_path, "test_reconcile.py", bad_rc)
    assert any("asserts non-zero failure returncode (2)" in h for h in hints_rc), hints_rc

    clean = bad_rc.replace("self.assertEqual(r.returncode, 2)", "self.assertEqual(r.returncode, 0)")
    hints_clean = _lint(tmp_path, "test_reconcile.py", clean)
    assert not any("[AST Bug Warning:" in h for h in hints_clean), hints_clean


def test_executor_cli_exit_hint_vs_mismatch_hint_and_3x_streak() -> None:
    cfg = HarnessConfig(max_executor_turns_per_step=8)

    def _run_seq(cmd_out: str, repeat_cmd: int = 1, edit_between: bool = False) -> list[str]:
        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="write_file",
                description="Write",
                parameters={"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
                handler=lambda path, content="": f"Wrote 5 chars to {path}.",
                group="core",
                read_only=False,
            )
        )
        reg.register(
            ToolSpec(
                name="run_command",
                description="Run",
                parameters={"type": "object", "properties": {"commands": {"type": "array", "items": {"type": "string"}}}},
                handler=lambda commands: cmd_out,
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
                    return LLMResponse(content="", tool_calls=[ToolCall("w1", "write_file", {"path": "test_a.py", "content": "pass"})], model_id="m", provider="p")
                if edit_between and self.n == 3:
                    return LLMResponse(content="", tool_calls=[ToolCall("w2", "write_file", {"path": "test_a.py", "content": "pass2"})], model_id="m", provider="p")
                total_cmds = repeat_cmd + (1 if edit_between else 0)
                if self.n <= 1 + total_cmds:
                    return LLMResponse(content="", tool_calls=[ToolCall(f"r{self.n}", "run_command", {"commands": ["python -m unittest"]})], model_id="m", provider="p")
                return LLMResponse(content="Done.", tool_calls=[], model_id="m", provider="p")

        ex = DisposableExecutor(cfg, _R(), reg, ObservationFolder(cache=MagicMock()))  # type: ignore[arg-type]
        rc = asyncio.run(ex.execute_step(PlanStep(index=1, objective="Run tests", acceptance_criteria="ok", profile=ProfileName.BUILDER)))
        return [ev.output for ev in rc.tool_events if ev.tool_name == "run_command"]

    rc_outs = _run_seq("$ python -m unittest\n[exit=1]\nself.assertEqual(r.returncode, 0)\nAssertionError: 2 != 0")
    assert "[Subprocess CLI Exit Hint:" in rc_outs[0]
    assert "[Test Assertion Mismatch Hint:" not in rc_outs[0]

    mm_outs = _run_seq("$ python -m unittest\n[exit=1]\nself.assertEqual(len(records), 1)\nAssertionError: 2 != 1", repeat_cmd=3)
    assert "[Test Assertion Mismatch Hint:" in mm_outs[0]
    assert "[Subprocess CLI Exit Hint:" not in mm_outs[0]
    assert "[Action Required:" not in mm_outs[1]
    assert "[Action Required:" in mm_outs[2]

    reset_outs = _run_seq("$ python -m unittest\n[exit=1]\nAssertionError: 2 != 1", repeat_cmd=3, edit_between=True)
    assert not any("[Action Required:" in o for o in reset_outs), reset_outs


def test_build_scorecard_v27_markdown() -> None:
    md = build_scorecard_v27_markdown(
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
    assert "Benchmark Scorecard v27" in md
