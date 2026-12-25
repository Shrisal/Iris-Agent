"""Offline regression tests for Plan_v28 precision sweep (5 v27 failure reproductions)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from harness.config.settings import HarnessConfig
from harness.context.folder import ObservationCache, ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.router.models import ChatMessage, LLMResponse, Role, ToolCall
from harness.tools.core_tools import _lint_python_ast, _sanitize_line_prefixes_if_syntax_error, register_core_tools
from harness.tools.registry import ToolRegistry


def test_multiline_single_quoted_string_auto_heal(tmp_path: Path) -> None:
    """Meta Llama Suite 14: literal newline inside single-quoted JSON string auto-heals safely."""
    target = tmp_path / "test_reconcile.py"
    bad_code = (
        "import unittest\n"
        "from pathlib import Path\n"
        "from tempfile import TemporaryDirectory\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    def test_refunds(self):\n"
        "        with TemporaryDirectory() as tmpdir:\n"
        "            ledger_path = Path(tmpdir) / 'ledger.json'\n"
        "            ledger_path.write_text('[{\"id\": \"ord_101\", \"status\": \"PAID\"},\n"
        "  {\"id\": \"ord_102\", \"status\": \"REFUNDED\"}]', encoding='utf-8')\n"
    )
    healed, err = _sanitize_line_prefixes_if_syntax_error(target, bad_code)
    assert err is None
    assert "\\n" in healed
    assert "ord_101" in healed and "ord_102" in healed

    # Verify the healed literal evaluates to valid JSON when parsed
    ns: dict[str, Any] = {}
    exec(healed, ns)
    # Run the test body to make sure JSON inside the healed string is parseable
    t = ns["TestReconcile"]("test_refunds")
    t.test_refunds()

    # Genuinely unclosed string still fails with Syntax Recovery Hint
    truly_broken = "x = 'unclosed string with no end\n"
    orig, err2 = _sanitize_line_prefixes_if_syntax_error(target, truly_broken)
    assert err2 is not None
    assert "[Syntax Recovery Hint:" in err2
    assert orig == truly_broken


def test_testcase_zero_methods_and_missing_local_attr_call(tmp_path: Path) -> None:
    """Qwen MoE Suite 14: class-body self / 0 def test_* methods AND reconcile.main() flagged."""
    (tmp_path / "reconcile.py").write_text(
        "def reconcile(ledger_path='ledger.json', out_path='summary.json'):\n"
        "    return {'net_cents': 0, 'refunds_skipped': 0}\n",
        encoding="utf-8",
    )
    bad_test = (
        "import unittest\n"
        "from unittest.mock import patch\n"
        "import reconcile\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    with patch('builtins.print'):\n"
        "        result = reconcile.reconcile()\n"
        "        self.assertEqual(result['net_cents'], 0)\n"
        "        reconcile.main()\n"
    )
    hints = _lint_python_ast(tmp_path, tmp_path / "test_reconcile.py", bad_test)
    joined = "\n".join(hints)
    assert "no function or attribute 'main'" in joined
    assert "defines 0 'def test_*(self):' methods" in joined

    good_test = (
        "import unittest\n"
        "import reconcile\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        res = reconcile.reconcile()\n"
        "        self.assertEqual(res['net_cents'], 0)\n"
    )
    good_hints = _lint_python_ast(tmp_path, tmp_path / "test_reconcile.py", good_test)
    assert not any("AST Bug Warning" in h for h in good_hints)


def test_flag_only_argparse_positional_and_unwired_temp_fixture(tmp_path: Path) -> None:
    """Compact 24B Suite 14: positional arg to flag-only parser & temp fixture without cwd=."""
    (tmp_path / "reconcile.py").write_text(
        "import argparse\n"
        "if __name__ == '__main__':\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--dry-run', action='store_true')\n"
        "    args = parser.parse_args()\n"
        "    print('net_cents=0 refunds_skipped=0')\n",
        encoding="utf-8",
    )
    bad_pos = (
        "import subprocess, tempfile, unittest\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    def test_pos(self):\n"
        "        ledger_path = 'x.json'\n"
        "        r = subprocess.run(['python', 'reconcile.py', '--dry-run', ledger_path], capture_output=True, text=True)\n"
        "        self.assertEqual(r.returncode, 0)\n"
    )
    hints_pos = _lint_python_ast(tmp_path, tmp_path / "test_reconcile.py", bad_pos)
    assert any("positional CLI argument" in h for h in hints_pos)

    bad_unwired = (
        "import json, subprocess, tempfile, unittest\n"
        "from pathlib import Path\n"
        "def create_temp_ledger(records):\n"
        "    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:\n"
        "        json.dump(records, f)\n"
        "        return f.name\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    def test_dry_run(self):\n"
        "        ledger_path = create_temp_ledger([{'id': '1'}])\n"
        "        try:\n"
        "            r = subprocess.run(['python', 'reconcile.py', '--dry-run'], capture_output=True, text=True)\n"
        "            self.assertEqual(r.returncode, 0)\n"
        "        finally:\n"
        "            Path(ledger_path).unlink()\n"
    )
    hints_unwired = _lint_python_ast(tmp_path, tmp_path / "test_reconcile.py", bad_unwired)
    assert any("creates temporary test fixture" in h for h in hints_unwired)

    good_subproc = (
        "import json, subprocess, sys, unittest\n"
        "from pathlib import Path\n"
        "from tempfile import TemporaryDirectory\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    def test_dry_run(self):\n"
        "        with TemporaryDirectory() as tmpdir:\n"
        "            (Path(tmpdir) / 'ledger.json').write_text(json.dumps([]), encoding='utf-8')\n"
        "            script = str(Path(__file__).resolve().parent / 'reconcile.py')\n"
        "            r = subprocess.run([sys.executable, script, '--dry-run'], cwd=tmpdir, capture_output=True, text=True)\n"
        "            self.assertEqual(r.returncode, 0)\n"
    )
    good_hints = _lint_python_ast(tmp_path, tmp_path / "test_reconcile.py", good_subproc)
    assert not any("AST Bug Warning" in h for h in good_hints)


def test_csv_writerows_appended_fstring_flagged(tmp_path: Path) -> None:
    """Meta Llama Suite 12: lines.append(f'TOTAL,{total}') inside 2D writerows list."""
    bad_csv = (
        "import csv, json\n"
        "from pathlib import Path\n"
        "def export_csv(in_path='customers_raw.json', out_path='customers.csv'):\n"
        "    rows = json.loads(Path(in_path).read_text(encoding='utf-8'))\n"
        "    lines = []\n"
        "    for r in rows:\n"
        "        lines.append([r['id'], r['name'].strip(), r['city']])\n"
        "    total = len(rows)\n"
        "    lines.append(f'TOTAL,{total}')\n"
        "    with Path(out_path).open('w', encoding='utf-8', newline='') as f:\n"
        "        csv.writer(f).writerows([['id', 'name', 'city']] + lines + [['TOTAL', '', total]])\n"
    )
    hints = _lint_python_ast(tmp_path, tmp_path / "export_customers.py", bad_csv)
    assert any("appends a string/f-string" in h for h in hints)

    good_csv = (
        "import csv, json\n"
        "from pathlib import Path\n"
        "def export_csv(in_path='customers_raw.json', out_path='customers.csv'):\n"
        "    rows = json.loads(Path(in_path).read_text(encoding='utf-8'))\n"
        "    lines = []\n"
        "    for r in rows:\n"
        "        lines.append([r['id'], r['name'].strip(), r['city']])\n"
        "    total = len(rows)\n"
        "    with Path(out_path).open('w', encoding='utf-8', newline='') as f:\n"
        "        csv.writer(f).writerows([['id', 'name', 'city']] + lines + [['TOTAL', '', total]])\n"
    )
    good_hints = _lint_python_ast(tmp_path, tmp_path / "export_customers.py", good_csv)
    assert not any("AST Bug Warning" in h for h in good_hints)


class _ScriptedRouter:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.seen_messages: list[list[ChatMessage]] = []

    async def chat(self, role: Role, messages: list[ChatMessage], **kwargs: Any) -> LLMResponse:
        self.seen_messages.append(list(messages))
        return self._responses.pop(0)


def test_finish_step_enforces_pref_and_ast_bug_and_ran_zero_tests(tmp_path: Path) -> None:
    """Compact 24B Suite 11 T4: finish_step enforces 2-shot file:line + bullets; Ran 0 tests rejected."""
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data", max_executor_turns_per_step=8)
    obs_cache = ObservationCache(cfg.data_dir / "obs_cache")
    registry = ToolRegistry()
    register_core_tools(registry, tmp_path, obs_cache, sandbox_mode=True)
    folder = ObservationFolder(obs_cache, fold_after_turns=10, fold_min_chars=5000, fold_threshold_tokens=99_000)

    # 1. Preference guard blocks finish_step twice until exact invoice.py:2 colon syntax + bullets
    router = _ScriptedRouter(
        [
            LLMResponse(
                content="",
                model_id="mock/m",
                provider="mock",
                tool_calls=[ToolCall("c1", "finish_step", {"summary": "invoice.py (line 2) raises ValueError."})],
            ),
            LLMResponse(
                content="",
                model_id="mock/m",
                provider="mock",
                tool_calls=[ToolCall("c2", "finish_step", {"summary": "- invoice.py (line 2) raises ValueError."})],
            ),
            LLMResponse(
                content="",
                model_id="mock/m",
                provider="mock",
                tool_calls=[ToolCall("c3", "finish_step", {"summary": "- invoice.py:2 raises ValueError."})],
            ),
        ]
    )
    executor = DisposableExecutor(cfg, router, registry, folder)  # type: ignore[arg-type]
    step = PlanStep(index=1, profile="builder", objective="Summarize invoice.py", acceptance_criteria="ok")
    k_slice = "[Active User Preferences — Must Follow]\n- Always use bullet-point summaries citing file:line\n\n"
    receipt = asyncio.run(executor.execute_step(step, knowledge_slice=k_slice))
    assert receipt.turns_used == 3
    assert "invoice.py:2" in receipt.summary
    assert receipt.summary.startswith("- ")

    # 2. Unittest guard rejects "Ran 0 tests" from counting as a passing unittest run
    router2 = _ScriptedRouter(
        [
            LLMResponse(
                content="",
                model_id="mock/m",
                provider="mock",
                tool_calls=[
                    ToolCall(
                        "u1",
                        "write_file",
                        {"path": "test_demo.py", "content": "x = 1\n"},
                    )
                ],
            ),
            LLMResponse(
                content="",
                model_id="mock/m",
                provider="mock",
                tool_calls=[
                    ToolCall(
                        "u2",
                        "run_command",
                        {"commands": ["python -m unittest discover"]},
                    )
                ],
            ),
            LLMResponse(
                content="",
                model_id="mock/m",
                provider="mock",
                tool_calls=[ToolCall("u3", "finish_step", {"summary": "Done"})],
            ),
            LLMResponse(
                content="Done after warning.",
                model_id="mock/m",
                provider="mock",
                tool_calls=[],
            ),
        ]
    )
    executor2 = DisposableExecutor(cfg, router2, registry, folder)  # type: ignore[arg-type]
    step2 = PlanStep(
        index=1,
        profile="builder",
        objective="Add unittest tests for demo behavior.",
        acceptance_criteria="ok",
    )
    receipt2 = asyncio.run(executor2.execute_step(step2))
    assert receipt2.turns_used == 4
    tool_outputs = "\n".join(ev.output for ev in receipt2.tool_events)
    assert "[Unittest Warning:" in tool_outputs
    # Check that finish_step at turn 3 was blocked with the unittest message
    t3_last_msg = router2.seen_messages[3][-1].content
    assert "Blocked finish_step" in t3_last_msg
    assert "unit tests" in t3_last_msg
