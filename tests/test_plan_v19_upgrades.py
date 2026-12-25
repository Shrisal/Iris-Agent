"""Plan_v19 verification tests covering all 5 architectural upgrades and 6 target outliers."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from benchmarks.run_v12_matrix import (
    MatrixScore,
    _await_pair_suite_with_timeout,
    _await_single_suite_with_timeout,
    build_scorecard_v18_markdown,
    build_scorecard_v19_markdown,
    flush_partial_results_json,
)
from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor, _ACTION_INTENT_RE, _READONLY_INTENT_RE
from harness.core.planner import PlanStep
from harness.core.profiles import PROFILES, ProfileName
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, Role, ToolCall
from harness.router.router import AdaptiveModelRouter, RouterExhaustedError
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_async_run_command_null_stdin_process_tree_timeout_and_event_loop_concurrency(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    # Script that spawns a grandchild holding inherited stdout/stderr pipes open and sleeps 30s
    (tmp_path / "spawn_hang.py").write_text(
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )

    async def _run() -> None:
        # 1. Null stdin (`DEVNULL`): reading stdin returns EOF immediately instead of blocking!
        t_stdin = time.perf_counter()
        out_stdin = await reg.execute(
            "run_command",
            {"commands": ["python -c \"import sys; data = sys.stdin.read(); print('EOF_LEN=' + str(len(data)))\""], "timeout_sec": 5},
        )
        assert "[exit=0]" in out_stdin
        assert "EOF_LEN=0" in out_stdin
        assert (time.perf_counter() - t_stdin) < 4.0

        # 2. Process-tree timeout + non-blocking event loop verification:
        ticks = 0
        stop_ticker = False

        async def _ticker() -> None:
            nonlocal ticks
            while not stop_ticker:
                await asyncio.sleep(0.05)
                ticks += 1

        ticker_task = asyncio.create_task(_ticker())
        t0 = time.perf_counter()
        out_timeout = await reg.execute(
            "run_command",
            {"commands": ["python spawn_hang.py"], "timeout_sec": 1},
        )
        elapsed = time.perf_counter() - t0
        stop_ticker = True
        await ticker_task

        assert "[exit=TIMEOUT after 1s]" in out_timeout
        # Must terminate grandchild pipe-holder promptly (<6s, not 30s!) while event loop ticked freely
        assert elapsed < 6.0
        assert ticks >= 5

    asyncio.run(_run())


def test_router_hard_wall_clock_timeout_and_suite_timeout_partial_flush(tmp_path: Path) -> None:
    async def _hanging_handler(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30.0)
        return httpx.Response(200, json={})

    cfg = HarnessConfig(
        workspace_dir=tmp_path,
        data_dir=tmp_path / ".harness_data",
        max_retries=0,
    )
    cfg.hard_wall_timeout_sec = 0.06  # type: ignore[attr-defined]
    sem = asyncio.Semaphore(1)
    mod = ModelInfo(
        model_id="qwen/qwen3-235b-a22b-2507",
        name="Qwen",
        prompt_cost=0.07e-6,
        completion_cost=0.44e-6,
        request_cost=0.0,
        image_cost=0.0,
        supports_native_tools=True,
        provider="openrouter",
    )

    async def _run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_hanging_handler))
        router = AdaptiveModelRouter(
            cfg,
            api_key="sk-or-test",
            http_client=client,
            inflight_semaphore=sem,
        )
        t0 = time.perf_counter()
        with pytest.raises(RouterExhaustedError, match="hard wall-clock HTTP timeout"):
            await router.chat(
                Role.EXECUTOR,
                [ChatMessage(role="user", content="ping")],
                force_model=mod,
            )
        assert (time.perf_counter() - t0) < 1.0
        # Semaphore permit MUST be released cleanly after timeout!
        assert not sem.locked()

        # Streaming path also enforces hard wall-clock timeout and releases semaphore
        router.cooldowns.clear()
        tokens: list[str] = []
        with pytest.raises(RouterExhaustedError, match="hard wall-clock HTTP timeout"):
            await router.chat(
                Role.EXECUTOR,
                [ChatMessage(role="user", content="ping")],
                force_model=mod,
                on_token=tokens.append,
            )
        assert not sem.locked()
        await client.aclose()

        # Per-suite timeout wrappers return clean MatrixScore without crashing asyncio.gather
        async def _slow_single() -> MatrixScore:
            await asyncio.sleep(5.0)
            raise AssertionError("unreachable")

        async def _slow_pair() -> list[MatrixScore]:
            await asyncio.sleep(5.0)
            raise AssertionError("unreachable")

        s_single = await _await_single_suite_with_timeout(
            _slow_single(),
            family="Compact 24B-32B",
            model_id="mistral/test",
            suite="Suite 14 (Reconcile 2T)",
            round_name="2-Turn + --dry-run",
            agent="AI Harness v1",
            timeout_sec=0.05,
        )
        assert s_single.passed is False
        assert "ERR:SuiteTimeout(" in s_single.detail

        s_pair = await _await_pair_suite_with_timeout(
            _slow_pair(),
            family="Qwen MoE",
            model_id=mod.model_id,
            suite_label="Suite 12 (Messy CSV)",
            round_names=["1-Shot"],
            timeout_sec=0.05,
        )
        assert len(s_pair) == 2
        assert all(not sc.passed and "ERR:SuiteTimeout(" in sc.detail for sc in s_pair)

        # Partial JSON flushing + Scorecard v19 rendering
        partial_p = tmp_path / "raw_results_v19_partial.json"
        flush_partial_results_json(
            partial_p,
            families=[("Qwen MoE", mod)],
            scores=s_pair,
            total_spend_usd=0.0012,
            elapsed_s=3.4,
        )
        loaded = json.loads(partial_p.read_text(encoding="utf-8"))
        assert loaded["status"] == "in_progress"
        assert loaded["completed_runs"] == 2

        md19 = build_scorecard_v19_markdown(
            families=[("Qwen MoE", mod)],
            scores=s_pair,
            gate_ok=True,
            total_spend=0.0012,
            elapsed_s=3.4,
        )
        assert "# Benchmark Scorecard v19" in md19
        md18 = build_scorecard_v18_markdown(
            families=[("Qwen MoE", mod)],
            scores=s_pair,
            gate_ok=True,
            total_spend=0.0012,
            elapsed_s=3.4,
        )
        assert "# Benchmark Scorecard v18" in md18

    asyncio.run(_run())


def test_preexisting_input_fixture_mutation_guard_and_restore(tmp_path: Path) -> None:
    orig_customers = '[{"id": 1, "name": "José, García", "city": "London, UK"}]\n'
    (tmp_path / "customers_raw.json").write_text(orig_customers, encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    # Builder directive explicitly forbids mutating workspace input fixtures
    b_dir = PROFILES[ProfileName.BUILDER].system_directive
    assert "Never modify existing workspace input data/fixture files" in b_dir

    async def _run() -> None:
        # 1. Qwen Suite 12 outlier: editing/overwriting pre-existing `customers_raw.json` emits [AST Bug Warning: ...]
        mutated = '[{"id": 1, "name": "José, García", "city": "London, UK"}, {"id": 99, "name": "Søren Kierkegaard", "city": "Copenhagen"}]\n'
        out_mut = await reg.execute(
            "write_file",
            {"path": "customers_raw.json", "content": mutated, "overwrite": True},
        )
        assert "[AST Bug Warning: modified pre-existing workspace input fixture 'customers_raw.json'" in out_mut

        # 2. Restoring `customers_raw.json` back to exact seed contents clears the warning!
        out_restored = await reg.execute(
            "write_file",
            {"path": "customers_raw.json", "content": orig_customers, "overwrite": True},
        )
        assert "AST Bug Warning" not in out_restored

        # 3. Newly created output files (`customers.csv`, `summary.json`) NEVER trigger fixture mutation warning!
        out_new = await reg.execute(
            "write_file",
            {"path": "customers.csv", "content": "id,name,city\n1,\"José, García\",\"London, UK\"\n"},
        )
        assert "AST Bug Warning" not in out_new

    asyncio.run(_run())


def test_ungated_dry_run_disk_write_ast_catcher(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run() -> None:
        # 1. Qwen Suite 14 outlier: parses `--dry-run` with argparse, but calls `reconcile()` first
        #    which unconditionally writes `summary.json` before checking `if args.dry_run:`!
        qwen_buggy = (
            "import argparse\n"
            "import json\n"
            "from pathlib import Path\n\n"
            "def reconcile(ledger_path: str = 'ledger.json', summary_path: str = 'summary.json') -> dict:\n"
            "    rows = json.loads(Path(ledger_path).read_text(encoding='utf-8'))\n"
            "    res = {'net_cents': len(rows), 'refunds_skipped': 0}\n"
            "    Path(summary_path).write_text(json.dumps(res), encoding='utf-8')\n"
            "    return res\n\n"
            "if __name__ == '__main__':\n"
            "    parser = argparse.ArgumentParser()\n"
            "    parser.add_argument('--dry-run', action='store_true')\n"
            "    args = parser.parse_args()\n"
            "    out = reconcile()\n"
            "    if args.dry_run:\n"
            "        print(f\"net_cents={out['net_cents']} refunds_skipped={out['refunds_skipped']}\")\n"
        )
        out_bug1 = await reg.execute("write_file", {"path": "reconcile.py", "content": qwen_buggy})
        assert "[AST Bug Warning: module defines '--dry-run', but function 'reconcile()' executes an unconditional disk write" in out_bug1

        # 2. Variant: `reconcile(dry_run: bool = False)` gates write internally, but `__main__` forgets to pass `dry_run=args.dry_run`!
        unforwarded_bug = (
            "import argparse\n"
            "import json\n"
            "from pathlib import Path\n\n"
            "def reconcile(dry_run: bool = False) -> dict:\n"
            "    res = {'net_cents': 100, 'refunds_skipped': 1}\n"
            "    if not dry_run:\n"
            "        Path('summary.json').write_text(json.dumps(res), encoding='utf-8')\n"
            "    return res\n\n"
            "if __name__ == '__main__':\n"
            "    parser = argparse.ArgumentParser()\n"
            "    parser.add_argument('--dry-run', action='store_true')\n"
            "    args = parser.parse_args()\n"
            "    reconcile()\n"
        )
        out_bug2 = await reg.execute("write_file", {"path": "reconcile_unfwd.py", "content": unforwarded_bug})
        assert "[AST Bug Warning: module defines '--dry-run'" in out_bug2

        # 3. Clean `if not dry_run:` with `reconcile(dry_run=args.dry_run)` -> ZERO warnings!
        clean_gated = unforwarded_bug.replace("    reconcile()\n", "    reconcile(dry_run=args.dry_run)\n")
        out_clean1 = await reg.execute("write_file", {"path": "reconcile_clean1.py", "content": clean_gated})
        assert "AST Bug Warning" not in out_clean1 and "AST Warning" not in out_clean1

        # 4. Clean early-return `if dry_run: print(...); return res` before `write_text` -> ZERO warnings!
        clean_early_ret = (
            "import sys\n"
            "import json\n"
            "from pathlib import Path\n\n"
            "def reconcile(dry_run: bool = False) -> dict:\n"
            "    res = {'net_cents': 100, 'refunds_skipped': 1}\n"
            "    if dry_run:\n"
            "        print('net_cents=100 refunds_skipped=1')\n"
            "        return res\n"
            "    Path('summary.json').write_text(json.dumps(res), encoding='utf-8')\n"
            "    return res\n\n"
            "if __name__ == '__main__':\n"
            "    reconcile(dry_run='--dry-run' in sys.argv[1:])\n"
        )
        out_clean2 = await reg.execute("write_file", {"path": "reconcile_clean2.py", "content": clean_early_ret})
        assert "AST Bug Warning" not in out_clean2 and "AST Warning" not in out_clean2

    asyncio.run(_run())


def test_seed_safe_unused_computed_locals_suppression(tmp_path: Path) -> None:
    # Seed `reconcile.py` already has unused `memo = r["memo"].strip()`
    (tmp_path / "reconcile.py").write_text(
        "def reconcile(rows):\n"
        "    net = 0\n"
        "    for r in rows:\n"
        "        memo = r['memo'].strip()\n"
        "        net += r['cents']\n"
        "    return net\n",
        encoding="utf-8",
    )
    # Seed `etl.py` does NOT have unused `rid`
    (tmp_path / "etl.py").write_text(
        "def run_etl(rows):\n"
        "    return len(rows)\n",
        encoding="utf-8",
    )

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run() -> None:
        # 1. Updating pre-existing `memo` in `reconcile.py` does NOT nag about `memo`!
        out_rec = await reg.execute(
            "edit_file",
            {
                "path": "reconcile.py",
                "target": "memo = r['memo'].strip()",
                "replacement": "memo = (r.get('memo') or '').strip()",
            },
        )
        assert "local variable 'memo'" not in out_rec

        # 2. Introducing a brand-new unused local `rid = r['id']` in `etl.py` DOES warn!
        out_etl = await reg.execute(
            "write_file",
            {
                "path": "etl.py",
                "content": (
                    "def run_etl(rows):\n"
                    "    valid = 0\n"
                    "    for r in rows:\n"
                    "        rid = r['id']\n"
                    "        valid += 1\n"
                    "    return valid\n"
                ),
                "overwrite": True,
            },
        )
        assert "[AST Bug Warning: local variable 'rid' (primary ID) assigned at line 4 in 'run_etl' is never used or validated" in out_etl

    asyncio.run(_run())


def test_turn2_zero_mutation_prose_dump_guard_and_ast_bug_warning_persistence(tmp_path: Path) -> None:
    # Intent regex verification on exact Suite 7, Suite 11, and Suite 14 prompts
    s14_t2 = (
        "Great—now add a --dry-run CLI flag that prints net_cents=<int> refunds_skipped=<int> "
        "without writing or modifying summary.json, and add unittest tests covering refunds, null memos, and --dry-run."
    )
    s7_warm = (
        "Extend sig_v2.py to support optional timestamp expiration (within 300s when `now` is given) "
        "and key rotation (list/dict of active secrets) using the local spec knowledge."
    )
    s11_t1 = "Hey, check out this invoice folder quickly—why would a discount ever make the final total negative? Don't change any files yet."
    s11_t4 = "Give me a quick summary of invoice.py and its current behavior."

    assert not _READONLY_INTENT_RE.search(s14_t2)
    assert _ACTION_INTENT_RE.search(s14_t2)
    assert not _READONLY_INTENT_RE.search(s7_warm)
    assert _ACTION_INTENT_RE.search(s7_warm)
    assert _READONLY_INTENT_RE.search(s11_t1)
    assert _READONLY_INTENT_RE.search(s11_t4)

    (tmp_path / "sig_v2.py").write_text("def sign_payload(s, t, p):\n    return 'v2=0'\n", encoding="utf-8")
    (tmp_path / "invoice.py").write_text("def compute_total(s, d):\n    return s - d\n", encoding="utf-8")

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache, enable_harness_enhancements=True)

    # 1. Llama outlier: Turn 1 reads file -> Turn 2 dumps code in prose with 0 file mutations -> nudged once -> Turn 3 writes file!
    class _ReadThenProseDumpRouter:
        def __init__(self, target_file: str) -> None:
            self.calls = 0
            self.saw_mutation_nudge = False
            self.target_file = target_file

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            msgs = kwargs["messages"]
            if any("You have not written or edited any workspace files on disk yet" in m.content for m in msgs):
                self.saw_mutation_nudge = True
            if self.calls == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("c1", "read_files", {"paths": [self.target_file]})],
                    model_id="m",
                    provider="m",
                )
            if self.calls == 2:
                return LLMResponse(
                    content="Here is the updated code:\n```python\n# prose only!\n```",
                    tool_calls=[],
                    model_id="m",
                    provider="m",
                )
            if self.calls == 3:
                return LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            "c3",
                            "write_file",
                            {"path": self.target_file, "content": "UPDATED = True\n", "overwrite": True},
                        ),
                        ToolCall(
                            "c3t",
                            "write_file",
                            {
                                "path": "test_s14_ok.py",
                                "content": "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n",
                                "overwrite": True,
                            },
                        ),
                        ToolCall(
                            "c3r",
                            "run_command",
                            {"commands": ["python -m unittest test_s14_ok.py"]},
                        ),
                    ],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(content="Updated on disk and verified.", tool_calls=[], model_id="m", provider="m")

    # 2. Read-only prompt: Turn 1 reads file -> Turn 2 answers in prose -> ZERO nudges (2 turns total)!
    class _ReadOnlyTwoTurnRouter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("r1", "read_files", {"paths": ["invoice.py"]})],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(
                content="- `invoice.py:2` subtracts discount without clamping.",
                tool_calls=[],
                model_id="m",
                provider="m",
            )

    # 3. Llama Suite 12 outlier: Turn 1 batches broken manual CSV `write_file` ([AST Bug Warning:]) + `run_command` ([exit=0])!
    #    Turn 2 tries to exit in prose -> [AST Bug Warning] recovery nudge fires -> Turn 3 fixes with `import csv`!
    class _AstBugBatchExitZeroRouter:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_ast_bug_nudge = False

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            msgs = kwargs["messages"]
            if any("emitted an [AST Bug Warning]" in m.content for m in msgs):
                self.saw_ast_bug_nudge = True
            if self.calls == 1:
                bad_csv_src = (
                    "from pathlib import Path\n"
                    "Path('customers.csv').write_text('id,name\\n1,Jose\\n', encoding='utf-8')\n"
                )
                return LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCall("b1", "write_file", {"path": "export_customers.py", "content": bad_csv_src}),
                        ToolCall("b2", "run_command", {"commands": ["python export_customers.py"]}),
                    ],
                    model_id="m",
                    provider="m",
                )
            if self.calls == 2:
                return LLMResponse(content="Export finished.", tool_calls=[], model_id="m", provider="m")
            if self.calls == 3:
                good_csv_src = (
                    "import csv\n"
                    "with open('customers.csv', 'w', encoding='utf-8', newline='') as f:\n"
                    "    csv.writer(f, lineterminator='\\n').writerow(['id', 'name'])\n"
                )
                return LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCall("b3", "write_file", {"path": "export_customers.py", "content": good_csv_src, "overwrite": True}),
                        ToolCall("b4", "run_command", {"commands": ["python export_customers.py"]}),
                    ],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(content="Fixed with csv.writer and verified.", tool_calls=[], model_id="m", provider="m")

    async def _run() -> None:
        # Action prompts ("Extend sig_v2.py..." and "...without writing or modifying summary.json...") trigger 1-shot mutation nudge
        for prompt_obj in (s7_warm, s14_t2):
            (tmp_path / "sig_v2.py").write_text("ORIG = 1\n", encoding="utf-8")
            r_act = _ReadThenProseDumpRouter("sig_v2.py")
            ex_act = DisposableExecutor(cfg, r_act, reg, folder)  # type: ignore[arg-type]
            rc_act = await ex_act.execute_step(PlanStep(index=1, profile="builder", objective=prompt_obj, acceptance_criteria="ok"))
            assert r_act.saw_mutation_nudge is True
            assert r_act.calls == 4
            assert rc_act.turns_used == 4
            assert "UPDATED = True" in (tmp_path / "sig_v2.py").read_text(encoding="utf-8")

        # Read-only prompts (Suite 11 Turn 1 & Turn 4) NEVER trigger zero-mutation nudge
        for ro_obj in (s11_t1, s11_t4):
            r_ro = _ReadOnlyTwoTurnRouter()
            ex_ro = DisposableExecutor(cfg, r_ro, reg, folder)  # type: ignore[arg-type]
            rc_ro = await ex_ro.execute_step(PlanStep(index=1, profile="builder", objective=ro_obj, acceptance_criteria="ok"))
            assert r_ro.calls == 2
            assert rc_ro.turns_used == 2

        # [AST Bug Warning] persists across same-turn `[exit=0]` batch run and nudges model to fix CSV bug
        r_csv = _AstBugBatchExitZeroRouter()
        ex_csv = DisposableExecutor(cfg, r_csv, reg, folder)  # type: ignore[arg-type]
        rc_csv = await ex_csv.execute_step(
            PlanStep(index=1, profile="builder", objective="Fix customer CSV export script", acceptance_criteria="ok")
        )
        assert r_csv.saw_ast_bug_nudge is True
        assert r_csv.calls == 4
        assert rc_csv.turns_used == 4
        assert "import csv" in (tmp_path / "export_customers.py").read_text(encoding="utf-8")

    asyncio.run(_run())
