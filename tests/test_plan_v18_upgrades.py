"""Plan_v18 verification tests covering all 6 architectural upgrades."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from benchmarks.fixtures import generate_suite8_multitrap_etl
from benchmarks.run_v12_matrix import (
    FAMILY_AGENT_CAPS_USD,
    MATRIX_CAP_USD,
    MatrixScore,
    build_scorecard_v18_markdown,
)
from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.context.session import SessionThread
from harness.context.xray import build_workspace_xray_with_preload
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import PROFILES, ProfileName
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, ToolCall
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_unwired_cli_flag_in_dunder_main_ast_warning(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run() -> None:
        # 1. Exact Mistral Suite 14 bug: added `dry_run: bool = False` to `def reconcile(...)`
        #    while leaving `if __name__ == '__main__': reconcile()` without sys.argv / argparse!
        unwired_src = (
            "import json\n"
            "from pathlib import Path\n\n"
            "def reconcile(ledger_path: str = 'ledger.json', out_path: str = 'summary.json', dry_run: bool = False) -> dict:\n"
            "    rows = json.loads(Path(ledger_path).read_text(encoding='utf-8'))\n"
            "    res = {'net_cents': len(rows), 'refunds_skipped': 0}\n"
            "    if dry_run:\n"
            "        print('net_cents=0 refunds_skipped=0')\n"
            "    else:\n"
            "        Path(out_path).write_text(json.dumps(res), encoding='utf-8')\n"
            "    return res\n\n"
            "if __name__ == '__main__':\n"
            "    reconcile()\n"
        )
        out_unwired = await reg.execute("write_file", {"path": "reconcile.py", "content": unwired_src})
        assert (
            "[AST Bug Warning: 'if __name__ == \"__main__\":' calls 'reconcile()' without parsing sys.argv or argparse—"
            "CLI flags (e.g. '--dry-run') passed on the command line will be ignored!"
        ) in out_unwired

        # 2. Wired via sys.argv -> ZERO warning!
        wired_argv = unwired_src.replace(
            "import json\n",
            "import json\nimport sys\n",
        ).replace(
            "    reconcile()\n",
            "    reconcile(dry_run='--dry-run' in sys.argv[1:])\n",
        )
        out_argv = await reg.execute("write_file", {"path": "reconcile.py", "content": wired_argv, "overwrite": True})
        assert "without parsing sys.argv or argparse" not in out_argv

        # 3. Wired via argparse -> ZERO warning!
        wired_ap = (
            "import argparse\n\n"
            "def reconcile(dry_run: bool = False) -> None:\n"
            "    if dry_run:\n"
            "        print('dry')\n\n"
            "if __name__ == '__main__':\n"
            "    ap = argparse.ArgumentParser()\n"
            "    ap.add_argument('--dry-run', action='store_true')\n"
            "    ns = ap.parse_args()\n"
            "    reconcile(dry_run=ns.dry_run)\n"
        )
        out_ap = await reg.execute("write_file", {"path": "reconcile_ap.py", "content": wired_ap})
        assert "AST Bug Warning" not in out_ap and "AST Warning" not in out_ap

    asyncio.run(_run())


def test_unreachable_dead_code_and_unused_computed_local_warnings(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run() -> None:
        # 1. Mistral Suite 8 `rid = row["id"]` assigned and never validated + zombie line after `continue`!
        buggy_etl = (
            "import csv\n"
            "from pathlib import Path\n\n"
            "def run_etl(csv_path: str = 'events.csv') -> dict:\n"
            "    valid_rows = 0\n"
            "    rejected_rows = 0\n"
            "    with Path(csv_path).open('r', encoding='utf-8-sig', newline='') as f:\n"
            "        for row in csv.DictReader(f):\n"
            "            rid = row['id']\n"
            "            amt = int(row['amt'])\n"
            "            if amt < 0:\n"
            "                rejected_rows += 1\n"
            "                continue\n"
            "                valid_rows += 1\n"
            "            valid_rows += 1\n"
            "    return {'valid_rows': valid_rows, 'rejected_rows': rejected_rows}\n"
        )
        out = await reg.execute("write_file", {"path": "etl.py", "content": buggy_etl})
        assert "[AST Warning: unreachable dead code at line 14 immediately after continue" in out
        assert (
            "[AST Bug Warning: local variable 'rid' (primary ID) assigned at line 9 in 'run_etl' is never used or validated"
        ) in out

        # 2. When `rid` IS validated (or prefixed with `_`) and dead code removed -> ZERO warnings!
        clean_etl = (
            "import csv\n"
            "from pathlib import Path\n\n"
            "def run_etl(csv_path: str = 'events.csv') -> dict:\n"
            "    valid_rows = 0\n"
            "    rejected_rows = 0\n"
            "    with Path(csv_path).open('r', encoding='utf-8-sig', newline='') as f:\n"
            "        for row in csv.DictReader(f):\n"
            "            rid = row['id']\n"
            "            _ignored = row.get('extra')\n"
            "            if not rid or not rid.strip():\n"
            "                rejected_rows += 1\n"
            "                continue\n"
            "            amt = int(row['amt'])\n"
            "            if amt < 0:\n"
            "                rejected_rows += 1\n"
            "                continue\n"
            "            valid_rows += 1\n"
            "    return {'valid_rows': valid_rows, 'rejected_rows': rejected_rows}\n"
        )
        out_clean = await reg.execute("write_file", {"path": "etl.py", "content": clean_etl, "overwrite": True})
        assert "unreachable dead code" not in out_clean
        assert "is never used or validated" not in out_clean

    asyncio.run(_run())


def test_xray_quoted_column_tagged_csv_edge_rows(tmp_path: Path) -> None:
    s8_dir = tmp_path / "suite8"
    generate_suite8_multitrap_etl(s8_dir)
    xray, _ = build_workspace_xray_with_preload(s8_dir)

    assert '",10" [empty id!]' in xray
    assert '"BAD5,-5" [neg amt]' in xray
    assert '"BAD2," [empty amt]' in xray
    for ln in xray.splitlines():
        if "events.csv" in ln and "(hdr:" in ln:
            hdr_part = ln[ln.index("(hdr:") : ln.rindex(")") + 1]
            assert len(hdr_part) <= 165


def test_1miss_fast_overwrite_recovery_on_small_non_test_files(tmp_path: Path) -> None:
    small_py = tmp_path / "reconcile.py"
    small_py.write_text("\n".join(f"x_{i} = {i}" for i in range(50)) + "\n", encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run() -> None:
        # Pre-read file first (simulating Hot-File Preload / read_files_seen)
        await reg.execute("read_files", {"paths": ["reconcile.py"]})

        # 1st miss on <=120L non-test file immediately prints full numbered file (<=90L) + [Fast Recovery: ...]
        miss1 = await reg.execute(
            "edit_file",
            {"path": "reconcile.py", "target": "NONEXISTENT_SNIPPET", "replacement": "x_0 = 99"},
        )
        assert "Full numbered file (50 lines):" in miss1
        assert (
            "[Fast Recovery: 'reconcile.py' is only 50 lines—"
            "call write_file(path='reconcile.py', content=..., overwrite=True)"
        ) in miss1

        # Also test 1-miss unlock allowing write_file without overwrite=True on a 160-line non-test file
        med_py = tmp_path / "service.py"
        med_py.write_text("\n".join(f"a_{i} = {i}" for i in range(160)) + "\n", encoding="utf-8")
        await reg.execute("edit_file", {"path": "service.py", "target": "NOPE", "replacement": "a_0 = 1"})
        rewritten = "\n".join(f"b_{i} = {i}" for i in range(162)) + "\n"
        w_ok = await reg.execute("write_file", {"path": "service.py", "content": rewritten})
        assert w_ok.startswith("Wrote ")

    asyncio.run(_run())


def test_superseded_error_1turn_compaction_and_lean_session_thread(tmp_path: Path) -> None:
    cache = ObservationCache(persist_dir=tmp_path / "obs")
    folder = ObservationFolder(
        cache=cache,
        fold_after_turns=2,
        fold_min_chars=1_200,
        fold_threshold_tokens=300,
        code_fold_after_turns=6,
    )

    err_dump = "Atomic rollback (reconcile.py): hunk #1 failed to match; ZERO changes written.\n" + (
        "  1: def reconcile(): pass\n" * 20
    )
    assert 350 <= len(err_dump) < 1_200  # Below fold_min_chars=1200, >=350 chars!
    code_slice = "=== reconcile.py (lines 1-40 of 40) ===\n" + ("x = 1234567890\n" * 100)

    # 1. Before a later tool succeeds: Turn-1 error stays 100% RAW!
    msgs_before = [
        ChatMessage(role="system", content="sys " * 250),
        ChatMessage(role="user", content="fix reconcile"),
        ChatMessage(role="assistant", content="t1"),
        ChatMessage(role="tool", name="read_files", tool_call_id="c0", content=code_slice),
        ChatMessage(role="tool", name="edit_file", tool_call_id="c1", content=err_dump),
        ChatMessage(role="assistant", content="t2"),
        ChatMessage(role="tool", name="edit_file", tool_call_id="c2", content="Error: still failing"),
    ]
    f_before, _ = folder.fold_messages(msgs_before)
    assert f_before[4].content == err_dump
    assert f_before[3].content == code_slice

    # 2. As soon as Turn-2 tool succeeds (`Wrote ...`): Turn-1 error dump folds immediately (1 turn old!),
    #    while Turn-1 `.py` code_slice stays 100% RAW!
    msgs_after = msgs_before[:-1] + [
        ChatMessage(role="tool", name="write_file", tool_call_id="c2", content="Wrote 410 chars to reconcile.py."),
    ]
    f_after, saved = folder.fold_messages(msgs_after)
    assert saved > 0
    assert f_after[4].content.startswith("[Folded obs_")
    assert f_after[3].content == code_slice

    # 3. SessionThread v18 defaults & Builder profile rules
    sess = SessionThread()
    assert sess.max_history_tokens == 650
    sess.record_turn("hello", "A" * 450)
    assert "A" * 330 not in sess.render()

    b_dir = PROFILES[ProfileName.BUILDER].system_directive
    assert "For small non-test files (<=70 lines)" in b_dir
    assert "Never create extra test_*.py files unless the prompt explicitly asks for unit tests" in b_dir
    assert "tempfile.TemporaryDirectory()" in b_dir


def test_2strike_unresolved_failure_forfeit_guard_and_v18_scorecard(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache)

    # Turn 1 fails -> Turn 2 forfeits (Nudge #1) -> Turn 3 fails -> Turn 4 forfeits (Nudge #2)
    # -> Turn 5 passes [exit=0] -> Turn 6 finishes cleanly!
    class _TwoFailureForfeitRouter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls in (1, 3):
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall(f"c{self.calls}", "run_command", {"commands": ["python -c \"import sys; sys.exit(1)\""]})],
                    model_id="m",
                    provider="m",
                )
            if self.calls in (2, 4):
                return LLMResponse(content="Premature quit while still failing.", tool_calls=[], model_id="m", provider="m")
            if self.calls == 5:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("c5", "run_command", {"commands": ["python -c \"print('ETL_OK')\""]})],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(content="ETL_OK valid_rows=128 rejected_rows=7", tool_calls=[], model_id="m", provider="m")

    async def _run() -> None:
        r = _TwoFailureForfeitRouter()
        ex = DisposableExecutor(cfg, r, reg, folder)  # type: ignore[arg-type]
        rc = await ex.execute_step(PlanStep(index=1, profile="builder", objective="Fix etl.py", acceptance_criteria="ok"))
        assert r.calls == 6
        assert rc.turns_used == 6
        assert "valid_rows=128" in rc.summary

    asyncio.run(_run())

    # Verify v18 caps & Tok/Pass columns in SCORECARD_v18.md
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
    md = build_scorecard_v18_markdown(
        families=[("Qwen MoE", mod)],
        scores=[
            MatrixScore("Qwen MoE", mod.model_id, "S14", "2T", "AI Harness v1", True, "ok", 12_000, 4_000, 500, 0.002, 4, 900.0, 0),
            MatrixScore("Qwen MoE", mod.model_id, "S14", "2T", "Hermes Baseline", True, "ok", 28_000, 4_000, 900, 0.005, 8, 1800.0, 2),
        ],
        gate_ok=True,
        total_spend=0.007,
        elapsed_s=9.0,
    )
    assert "Ours Tok/Pass" in md and "Hermes Tok/Pass" in md
    assert "12,000" in md and "28,000" in md
