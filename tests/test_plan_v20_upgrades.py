"""Plan_v20 verification tests covering all 6 surgical upgrades."""

from __future__ import annotations

import ast
import asyncio
import sys
from pathlib import Path
from typing import Any

from benchmarks.run_benchmarks import _build_ours
from benchmarks.run_v12_matrix import (
    ROUND_TIMEOUT_SEC,
    SUITE_TIMEOUT_SEC,
    MatrixScore,
    _await_round_with_timeout,
    build_scorecard_v18_markdown,
    build_scorecard_v19_markdown,
    build_scorecard_v20_markdown,
)
from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import PROFILES, ProfileName
from harness.router.models import LLMResponse, ModelInfo, ToolCall
from harness.router.router import AdaptiveModelRouter
from harness.tools.core_tools import _build_log_digest, _try_direct_python_argv, register_core_tools
from harness.tools.registry import ToolRegistry
from harness.tools.web_firewall import WebFirewall


def test_upgrade1_independent_per_round_timeout_isolation_and_v20_scorecard() -> None:
    assert ROUND_TIMEOUT_SEC == 240.0
    assert SUITE_TIMEOUT_SEC == 540.0

    mod = ModelInfo(
        model_id="deepseek/deepseek-chat-v3.2",
        name="DeepSeek",
        prompt_cost=0.14e-6,
        completion_cost=0.28e-6,
        request_cost=0.0,
        image_cost=0.0,
    )

    async def _run() -> None:
        # Simulate per-round isolated execution where Hermes hangs on one round
        # (both when Ours runs first AND when Hermes runs first, as in fam_idx % 2 == 1!)
        async def _fast_round(agent: str, r_name: str) -> MatrixScore:
            await asyncio.sleep(0.005)
            return MatrixScore(
                "DeepSeek", mod.model_id, "Suite 7 (Adv Web)", r_name,
                agent, True, "ok", 4_000, 1_000, 200, 0.001, 3, 20.0, 0,
            )

        async def _hung_round() -> MatrixScore:
            await asyncio.sleep(5.0)
            raise AssertionError("unreachable")

        # Case A (DeepSeek Suite 7): Ours R1+R2 pass; Hermes R1 passes, Hermes R2 times out -> 3 PASS + 1 RoundTimeout!
        o_scores: list[MatrixScore] = []
        h_scores: list[MatrixScore] = []
        for r_name in ("R1 Cold", "R2 Warm"):
            o_scores.append(
                await _await_round_with_timeout(
                    _fast_round("AI Harness v1", r_name),
                    family="DeepSeek",
                    model_id=mod.model_id,
                    suite="Suite 7 (Adv Web)",
                    round_name=r_name,
                    agent="AI Harness v1",
                    timeout_sec=0.05,
                )
            )
        h_scores.append(
            await _await_round_with_timeout(
                _fast_round("Hermes Baseline", "R1 Cold"),
                family="DeepSeek",
                model_id=mod.model_id,
                suite="Suite 7 (Adv Web)",
                round_name="R1 Cold",
                agent="Hermes Baseline",
                timeout_sec=0.05,
            )
        )
        h_scores.append(
            await _await_round_with_timeout(
                _hung_round(),
                family="DeepSeek",
                model_id=mod.model_id,
                suite="Suite 7 (Adv Web)",
                round_name="R2 Warm",
                agent="Hermes Baseline",
                timeout_sec=0.05,
            )
        )
        assert [s.passed for s in o_scores] == [True, True]
        assert h_scores[0].passed is True
        assert h_scores[1].passed is False
        assert "ERR:RoundTimeout(" in h_scores[1].detail

        # Case B (Meta Llama Suite 8, fam_idx=1 where Hermes runs first and stalls):
        # Hermes stall NEVER prevents AI Harness v1 from running and passing both rounds!
        h_first = await _await_round_with_timeout(
            _hung_round(),
            family="Meta Llama",
            model_id="meta-llama/llama-3.3-70b-instruct",
            suite="Suite 8 (ETL)",
            round_name="R2 Warm",
            agent="Hermes Baseline",
            timeout_sec=0.05,
        )
        o_after = await _await_round_with_timeout(
            _fast_round("AI Harness v1", "R1 Cold"),
            family="Meta Llama",
            model_id="meta-llama/llama-3.3-70b-instruct",
            suite="Suite 8 (ETL)",
            round_name="R1 Cold",
            agent="AI Harness v1",
            timeout_sec=0.05,
        )
        assert h_first.passed is False and "ERR:RoundTimeout(" in h_first.detail
        assert o_after.passed is True

        merged = [o_scores[0], h_scores[0], o_scores[1], h_scores[1]]
        md20 = build_scorecard_v20_markdown(
            families=[("DeepSeek", mod)],
            scores=merged,
            gate_ok=True,
            total_spend=0.003,
            elapsed_s=2.0,
        )
        assert "# Benchmark Scorecard v20" in md20
        assert "`2/2`" in md20
        assert "# Benchmark Scorecard v19" in build_scorecard_v19_markdown(
            families=[("DeepSeek", mod)], scores=merged, gate_ok=True, total_spend=0.003, elapsed_s=2.0
        )
        assert "# Benchmark Scorecard v18" in build_scorecard_v18_markdown(
            families=[("DeepSeek", mod)], scores=merged, gate_ok=True, total_spend=0.003, elapsed_s=2.0
        )

    asyncio.run(_run())


def test_upgrade2_midline_indent_no_double_shift_and_nested_same_name_def_blocker(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    # 1. Mistral Suite 8 `k=12` case: line 0 omitted 12 leading spaces (`ind0 == 0`),
    #    while body lines ALREADY have 16-space / 12-space indentation (`first_rest_ind == 16 > 4`)!
    etl_py = tmp_path / "etl.py"
    etl_py.write_text(
        "def run_etl(rows):\n"
        "    valid = 0\n"
        "    for row in rows:\n"
        "        if row.get('id'):\n"
        "            amt = int(row['amt'])\n"
        "            valid += 1\n"
        "    return valid\n",
        encoding="utf-8",
    )

    # 2. Mistral Suite 12 `k=4` case: 1-line indented target inside `export_csv` replaced by
    #    full module imports + `def export_csv(...)`!
    exp_py = tmp_path / "export_customers.py"
    orig_exp = (
        "import json\n"
        "from pathlib import Path\n\n"
        "def export_csv() -> None:\n"
        "    rows = json.loads(Path('customers_raw.json').read_text(encoding='utf-8'))\n"
        "    print(len(rows))\n"
    )
    exp_py.write_text(orig_exp, encoding="utf-8")

    async def _run() -> None:
        # Case 1: `k=12` midline-indent does NOT double-shift 16-space body lines to 28 spaces!
        out_etl = await reg.execute(
            "edit_file",
            {
                "path": "etl.py",
                "target": "amt = int(row['amt'])",
                "replacement": (
                    "try:\n"
                    "                amt = float(row['amt'])\n"
                    "            except ValueError:\n"
                    "                continue"
                ),
            },
        )
        assert out_etl.startswith("Updated etl.py")
        patched_etl = etl_py.read_text(encoding="utf-8")
        ast.parse(patched_etl)
        assert "            try:\n                amt = float(row['amt'])\n" in patched_etl
        assert "                            " not in patched_etl  # zero 28-space corruption!

        # Case 2a: 1-line inner target (`k=4`) -> top-level `import csv` + `def export_csv` is BLOCKED atomically!
        bad_splice = await reg.execute(
            "edit_file",
            {
                "path": "export_customers.py",
                "target": "rows = json.loads(Path('customers_raw.json').read_text(encoding='utf-8'))",
                "replacement": (
                    "import csv\n"
                    "import json\n"
                    "def export_csv() -> None:\n"
                    "    pass\n"
                ),
            },
        )
        assert bad_splice.startswith("Error (export_customers.py):")
        assert "Disk file was NOT modified" in bad_splice
        assert "[Fast Recovery: 'export_customers.py' is only 6 lines—call write_file(" in bad_splice
        assert exp_py.read_text(encoding="utf-8") == orig_exp

        # Case 2b: Multi-line inner target that nests `def export_csv` inside `def export_csv` is ALSO blocked!
        bad_nested = await reg.execute(
            "edit_file",
            {
                "path": "export_customers.py",
                "target": (
                    "    rows = json.loads(Path('customers_raw.json').read_text(encoding='utf-8'))\n"
                    "    print(len(rows))"
                ),
                "replacement": (
                    "    def export_csv() -> None:\n"
                    "        return None\n"
                    "    export_csv()"
                ),
            },
        )
        assert bad_nested.startswith("Error (export_customers.py):")
        assert "nest function(s) (export_csv)" in bad_nested
        assert "Disk file was NOT modified" in bad_nested
        assert "[Fast Recovery:" in bad_nested
        assert exp_py.read_text(encoding="utf-8") == orig_exp

    asyncio.run(_run())


def test_upgrade3_three_precision_ast_bug_warnings_qwen_and_llama(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    b_dir = PROFILES[ProfileName.BUILDER].system_directive
    assert "Path(__file__).resolve().parent" in b_dir
    assert "stop calling tools immediately" in b_dir

    async def _run() -> None:
        # 1. Qwen Suite 14 outlier: relative `../reconcile.py` with `cwd=tmpdir` -> [AST Bug Warning: ...]
        bad_subproc = (
            "import subprocess, sys, tempfile, unittest\n\n"
            "class TestCli(unittest.TestCase):\n"
            "    def test_dry(self):\n"
            "        with tempfile.TemporaryDirectory() as tmpdir:\n"
            "            subprocess.run([sys.executable, '../reconcile.py', '--dry-run'], cwd=tmpdir, check=True)\n"
        )
        out_sp_bad = await reg.execute("write_file", {"path": "test_reconcile.py", "content": bad_subproc})
        assert "[AST Bug Warning: subprocess call uses relative script path '../reconcile.py' with custom 'cwd=...'" in out_sp_bad
        assert "str(Path(__file__).resolve().parent / 'reconcile.py')" in out_sp_bad

        good_subproc = (
            "import subprocess, sys, tempfile, unittest\n"
            "from pathlib import Path\n\n"
            "SCRIPT = str(Path(__file__).resolve().parent / 'reconcile.py')\n\n"
            "class TestCli(unittest.TestCase):\n"
            "    def test_dry(self):\n"
            "        with tempfile.TemporaryDirectory() as tmpdir:\n"
            "            subprocess.run([sys.executable, SCRIPT, '--dry-run'], cwd=tmpdir, check=True)\n"
        )
        out_sp_ok = await reg.execute("write_file", {"path": "test_reconcile.py", "content": good_subproc, "overwrite": True})
        assert "AST Bug Warning" not in out_sp_ok

        # 2. Meta Llama Suite 14 Prompt 1 outlier: identical `if` and `else` branches!
        bad_ifelse = (
            "def reconcile(rows):\n"
            "    net_cents = 0\n"
            "    for r in rows:\n"
            "        if r['status'] == 'REFUNDED':\n"
            "            net_cents += int(r['cents'])\n"
            "        else:\n"
            "            net_cents += int(r['cents'])\n"
            "    return net_cents\n"
        )
        out_ie_bad = await reg.execute("write_file", {"path": "reconcile_ie.py", "content": bad_ifelse})
        assert "[AST Bug Warning: 'if' and 'else' branches at line 4 execute identical code" in out_ie_bad

        good_ifelse = bad_ifelse.replace(
            "        if r['status'] == 'REFUNDED':\n            net_cents += int(r['cents'])\n",
            "        if r['status'] == 'REFUNDED':\n            continue\n",
        )
        out_ie_ok = await reg.execute("write_file", {"path": "reconcile_ie.py", "content": good_ifelse, "overwrite": True})
        assert "AST Bug Warning" not in out_ie_ok

        # 3. Meta Llama Suite 12 outlier: merged `'TOTAL: ...'` cell in CSV `writerow`!
        bad_total_csv = (
            "import csv\n"
            "def export_csv(rows):\n"
            "    with open('customers.csv', 'w', encoding='utf-8', newline='') as f:\n"
            "        w = csv.writer(f, lineterminator='\\n')\n"
            "        w.writerow(['id', 'name', 'city'])\n"
            "        w.writerow(['', '', f'TOTAL: {len(rows)}'])\n"
        )
        out_csv_bad = await reg.execute("write_file", {"path": "export_customers.py", "content": bad_total_csv})
        assert "[AST Bug Warning: CSV summary row merges 'TOTAL: ...' into one cell" in out_csv_bad

        good_total_csv = bad_total_csv.replace("['', '', f'TOTAL: {len(rows)}']", "['TOTAL', '', len(rows)]")
        out_csv_ok = await reg.execute("write_file", {"path": "export_customers.py", "content": good_total_csv, "overwrite": True})
        assert "AST Bug Warning" not in out_csv_ok and "AST Warning" not in out_csv_ok

    asyncio.run(_run())


def test_upgrade4_zero_tool_turn2_mutation_guard_explicit_verifier_unittest_and_recency_pref(tmp_path: Path) -> None:
    (tmp_path / "etl.py").write_text("def run_etl(): return 1\n", encoding="utf-8")
    (tmp_path / "etl_verify.py").write_text("print('ETL_OK')\n", encoding="utf-8")
    (tmp_path / "reconcile.py").write_text("def reconcile(): return 1\n", encoding="utf-8")
    (tmp_path / "invoice.py").write_text("def compute_total(s, d):\n    return s - d\n", encoding="utf-8")

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache, enable_harness_enhancements=True)

    # A. Llama Suite 14 Prompt 2: Turn 1 returns prose (0 tools) AND Turn 2 returns prose (0 tools) ->
    #    Turn-2 Zero-Mutation Guard fires even when `len(tool_events) == 0`!
    class _ZeroToolsTwiceThenWriteRouter:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_turn1_sharpened = False
            self.saw_turn2_mutation_nudge = False

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            msgs = kwargs["messages"]
            if any("Do NOT output code only in plain text" in m.content for m in msgs):
                self.saw_turn1_sharpened = True
            if any("You have not written or edited any workspace files on disk yet" in m.content for m in msgs):
                self.saw_turn2_mutation_nudge = True
            if self.calls in (1, 2):
                return LLMResponse(content="```python\n# plain text code only\n```", tool_calls=[], model_id="m", provider="m")
            if self.calls == 3:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("w1", "write_file", {"path": "reconcile.py", "content": "X = 2\n", "overwrite": True})],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(content="Patched reconcile.py.", tool_calls=[], model_id="m", provider="m")

    # B. Mistral Suite 8 R2 Warm: edits `etl.py` on Turn 1, tries to exit on Turn 2 WITHOUT running `etl_verify.py`!
    class _SkipExplicitVerifierRouter:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_verify_nudge = False

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            msgs = kwargs["messages"]
            if any("explicitly requires running `etl_verify.py`" in m.content for m in msgs):
                self.saw_verify_nudge = True
            if self.calls == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("e1", "write_file", {"path": "etl.py", "content": "def run_etl(): return 128\n", "overwrite": True})],
                    model_id="m",
                    provider="m",
                )
            if self.calls == 2:
                return LLMResponse(content="Added deduplication.", tool_calls=[], model_id="m", provider="m")
            if self.calls == 3:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("v1", "run_command", {"commands": ["python etl_verify.py"]})],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(content="Verified ETL_OK.", tool_calls=[], model_id="m", provider="m")

    # C. Explicit `unittest` requirement guard: writes `reconcile.py` on Turn 1 without writing/running unit tests
    class _SkipUnittestReqRouter:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_ut_nudge = False

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            msgs = kwargs["messages"]
            if any("explicitly requires unit tests" in m.content for m in msgs):
                self.saw_ut_nudge = True
            if self.calls == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("u1", "write_file", {"path": "reconcile.py", "content": "X = 9\n", "overwrite": True})],
                    model_id="m",
                    provider="m",
                )
            if self.calls == 2:
                return LLMResponse(content="Done without tests.", tool_calls=[], model_id="m", provider="m")
            if self.calls == 3:
                return LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            "u2",
                            "write_file",
                            {
                                "path": "test_rec.py",
                                "content": "import unittest\nclass T(unittest.TestCase):\n    def test_a(self): self.assertEqual(1, 1)\n",
                                "overwrite": True,
                            },
                        ),
                        ToolCall("u3", "run_command", {"commands": ["python -m unittest test_rec.py"]}),
                    ],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(content="Added tests and passed unittest.", tool_calls=[], model_id="m", provider="m")

    # D. Mistral Suite 11 Turn 4: recency preference block + 1-shot `file:line` reformat nudge!
    class _MissingFileLinePrefRouter:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_recency_block = False
            self.saw_pref_nudge = False

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            msgs = kwargs["messages"]
            user0 = msgs[1].content
            if "[Active User Preferences — Must Follow in Final Answer]" in user0 and user0.index("Task:") < user0.index(
                "[Active User Preferences — Must Follow in Final Answer]"
            ):
                self.saw_recency_block = True
            if any("Reformat your final answer to strictly follow [Active User Preferences — Must Follow]" in m.content for m in msgs):
                self.saw_pref_nudge = True
            if self.calls == 1:
                # Bullet points, but forgot `invoice.py:<line>` citation!
                return LLMResponse(
                    content="- Subtracts discount from subtotal.\n- Raises ValueError if negative.",
                    tool_calls=[],
                    model_id="m",
                    provider="m",
                )
            return LLMResponse(
                content="- `invoice.py:1` defines `compute_total(s, d)`.\n- `invoice.py:2` returns `s - d`.",
                tool_calls=[],
                model_id="m",
                provider="m",
            )

    async def _run() -> None:
        r_a = _ZeroToolsTwiceThenWriteRouter()
        ex_a = DisposableExecutor(cfg, r_a, reg, folder)  # type: ignore[arg-type]
        rc_a = await ex_a.execute_step(PlanStep(index=1, profile="builder", objective="Fix reconcile.py bugs", acceptance_criteria="ok"))
        assert r_a.saw_turn1_sharpened is True
        assert r_a.saw_turn2_mutation_nudge is True
        assert r_a.calls == 4
        assert "Patched" in rc_a.summary

        r_b = _SkipExplicitVerifierRouter()
        ex_b = DisposableExecutor(cfg, r_b, reg, folder)  # type: ignore[arg-type]
        rc_b = await ex_b.execute_step(
            PlanStep(
                index=1,
                profile="builder",
                objective="Add duplicate row-id deduplication to etl.py and re-run etl_verify.py to confirm report.json still passes.",
                acceptance_criteria="ok",
            )
        )
        assert r_b.saw_verify_nudge is True
        assert r_b.calls == 4
        assert "ETL_OK" in rc_b.summary

        r_c = _SkipUnittestReqRouter()
        ex_c = DisposableExecutor(cfg, r_c, reg, folder)  # type: ignore[arg-type]
        rc_c = await ex_c.execute_step(
            PlanStep(
                index=1,
                profile="builder",
                objective="Update reconcile.py and add unittest tests covering refunds and null memos.",
                acceptance_criteria="ok",
            )
        )
        assert r_c.saw_ut_nudge is True
        assert r_c.calls == 4
        assert "passed unittest" in rc_c.summary

        pref_slice = (
            "[Active User Preferences — Must Follow]\n"
            "- Always provide bullet-point summaries citing file:line.\n"
            "(Format example: - concise point citing filename.py:12)\n\n"
            "[Workspace X-Ray]\ninvoice.py"
        )
        r_d = _MissingFileLinePrefRouter()
        ex_d = DisposableExecutor(cfg, r_d, reg, folder)  # type: ignore[arg-type]
        rc_d = await ex_d.execute_step(
            PlanStep(
                index=1,
                profile="builder",
                objective="Give me a quick summary of invoice.py and its current behavior.",
                acceptance_criteria="ok",
            ),
            knowledge_slice=pref_slice,
        )
        assert r_d.saw_recency_block is True
        assert r_d.saw_pref_nudge is True
        assert r_d.calls == 2
        assert "invoice.py:1" in rc_d.summary

    asyncio.run(_run())


def test_upgrade5_capped_deduplicated_log_digest_mixed_read_folding_and_direct_python_c(tmp_path: Path) -> None:
    # 1. Capped & deduplicated `_build_log_digest` (<=65 lines, <=3,400 chars, ERROR prioritized over WARN spam)
    noisy_lines = [f"2026-12-24 10:00:00 INFO worker heartbeat seq={i}" for i in range(1, 2501)]
    for w_i in range(50, 1850, 6):
        noisy_lines[w_i] = f"2026-12-24 10:01:00 WARN slow cache lookup key={w_i} took={w_i * 2}ms"
    noisy_lines[1920] = "2026-12-24 10:05:00 ERROR [pkg.ingest] ZeroDivisionError on empty batch"
    noisy_lines[2110] = "2026-12-24 10:06:00 CRITICAL [pkg.pipeline] region normalization mismatch ' us-east '"

    digest = _build_log_digest(noisy_lines)
    assert len(digest) <= 3_400
    assert len(digest.splitlines()) <= 65
    assert "ZeroDivisionError on empty batch" in digest
    assert "region normalization mismatch" in digest
    assert "similar lines omitted)" in digest

    # 2. `_build_ours` inherits active `fold_threshold_tokens=3_200, fold_min_chars=650` (no stale 8,500 override!)
    base_cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    assert base_cfg.fold_threshold_tokens == 3_200
    assert base_cfg.fold_min_chars == 650
    dummy_router = AdaptiveModelRouter(base_cfg, api_key="sk-test")
    eng, st, _ = _build_ours(tmp_path, tmp_path / ".hd", dummy_router, WebFirewall(resolve_dns=False))
    st.close()
    assert eng.config.fold_threshold_tokens == 3_200
    assert eng.config.fold_min_chars == 650

    # 3. `ObservationFolder` compacts aged `.log` sections inside mixed `read_files` while keeping `.py` hot!
    from harness.router.models import ChatMessage

    cache = ObservationCache()
    folder = ObservationFolder(cache=cache, fold_after_turns=2, fold_min_chars=650, fold_threshold_tokens=300)
    log_sec = "=== app.log (2500 lines, digest) ===\n" + ("10: ERROR bad record\n" * 60)
    py_sec = "=== pkg/ingest.py (lines 1-40 of 40) ===\n" + ("def ingest(x):\n    return x\n" * 20)
    mixed_read = f"{log_sec}\n\n{py_sec}"

    msgs = [
        ChatMessage(role="system", content="sys " * 300),
        ChatMessage(role="user", content="diagnose app.log"),
        ChatMessage(role="assistant", content="t1"),
        ChatMessage(role="tool", name="read_files", tool_call_id="c1", content=mixed_read),
        ChatMessage(role="assistant", content="t2"),
        ChatMessage(role="assistant", content="t3"),
    ]
    folded_msgs, saved_tok = folder.fold_messages(msgs)
    assert saved_tok > 100
    folded_tool = folded_msgs[3].content
    assert "[Folded log section -> obs_001; call expand_observation('obs_001') if needed]" in folded_tool
    # Active Python source section MUST remain 100% raw and hot!
    assert py_sec in folded_tool
    cached_obs = cache.get("obs_001")
    assert cached_obs is not None and "ERROR bad record" in cached_obs.raw_content

    # 4. Direct `python -c "..."` / `'...'` fast-path with semicolons inside quotes (zero PowerShell fallback!)
    argv_dq = _try_direct_python_argv('python -c "import math; x = int(math.sqrt(144)); assert x == 12; print(x)"')
    assert argv_dq == [
        sys.executable,
        "-c",
        "import math; x = int(math.sqrt(144)); assert x == 12; print(x)",
    ]
    argv_sq = _try_direct_python_argv("python -c 'a = 7; b = 6; print(a * b)'")
    assert argv_sq == [sys.executable, "-c", "a = 7; b = 6; print(a * b)"]
    # Unquoted outer shell pipes/redirections STILL return None (fall back to PowerShell)
    assert _try_direct_python_argv('python -c "print(1); print(2)" | findstr 2') is None
    assert _try_direct_python_argv('python -c "print(1); print(2)" > out.txt') is None

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    async def _run_c() -> None:
        out = await reg.execute(
            "run_command",
            {"commands": ['python -c "import json; d = {\'k\': 42}; assert d[\'k\'] == 42; print(\'FAST_C_OK\', json.dumps(d))"']},
        )
        assert "[exit=0]" in out
        assert 'FAST_C_OK {"k": 42}' in out

    asyncio.run(_run_c())
