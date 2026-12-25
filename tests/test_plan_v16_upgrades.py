"""Plan_v16 verification tests covering all 7 architectural upgrades & Suite 14."""

from __future__ import annotations

import ast
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from benchmarks.fixtures import generate_suite8_multitrap_etl
from benchmarks.hermes_baseline import HermesBaselineAgent
from benchmarks.run_benchmarks import _grade_suite8_r1, _grade_suite8_r2
from benchmarks.run_v12_matrix import (
    FAMILY_AGENT_CAPS_USD,
    MATRIX_CAP_USD,
    MatrixScore,
    _grade_suite14,
    _provision_suite14_seed,
    build_scorecard_v16_markdown,
    compute_matched_tok_stats,
)
from harness.config.settings import HarnessConfig, RoleBudgets
from harness.context.cache import ObservationCache
from harness.context.folder import _CODE_EXTS, ObservationFolder
from harness.context.xray import build_workspace_xray_with_preload
from harness.core.executor import DisposableExecutor, _looks_like_failure
from harness.core.planner import PlanStep
from harness.core.profiles import PROFILES, ProfileName
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, Role
from harness.router.router import AdaptiveModelRouter
from harness.router.shim import ToolCallShim
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_mistral_midline_single_line_target_multiline_replacement_ast_clean(tmp_path: Path) -> None:
    inv = tmp_path / "invoice.py"
    inv.write_text(
        "def compute_total(subtotal: float, discount: float) -> float:\n"
        "    return subtotal - discount\n",
        encoding="utf-8",
    )
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        # Exact Mistral 24B Suite 11 Turn 3b call: omitted 4 leading spaces on single-line target
        # with 0-indented multi-line replacement!
        out = await reg.execute(
            "edit_file",
            {
                "path": "invoice.py",
                "target": "return subtotal - discount",
                "replacement": (
                    "if subtotal - discount < 0:\n"
                    "    raise ValueError('Negative total')\n"
                    "return subtotal - discount"
                ),
            },
        )
        assert out.startswith("Updated invoice.py")
        patched = inv.read_text(encoding="utf-8")
        ast.parse(patched)
        expected = (
            "def compute_total(subtotal: float, discount: float) -> float:\n"
            "    if subtotal - discount < 0:\n"
            "        raise ValueError('Negative total')\n"
            "    return subtotal - discount\n"
        )
        assert patched == expected

        ns: dict[str, Any] = {}
        exec(patched, ns)
        assert ns["compute_total"](100, 15) == 85
        with pytest.raises(ValueError):
            ns["compute_total"](10, 25)

        # Also test 8-space class method with 2-line `if ...:\n    raise ...` block
        cls_py = tmp_path / "cls_inv.py"
        cls_py.write_text(
            "class Invoice:\n"
            "    def check(self, total: float) -> None:\n"
            "        pass\n",
            encoding="utf-8",
        )
        out_cls = await reg.execute(
            "edit_file",
            {
                "path": "cls_inv.py",
                "target": "pass",
                "replacement": "if total < 0:\n    raise ValueError('neg')",
            },
        )
        assert out_cls.startswith("Updated cls_inv.py")
        cls_patched = cls_py.read_text(encoding="utf-8")
        ast.parse(cls_patched)
        assert "        if total < 0:\n            raise ValueError('neg')\n" in cls_patched

        # Mid-statement prefix (`sub` before `total = 0`) MUST NOT match multi-line target!
        sub_py = tmp_path / "sub.py"
        orig_sub = "def f():\n    subtotal = 0\n    return subtotal\n"
        sub_py.write_text(orig_sub, encoding="utf-8")
        bad_mid = await reg.execute(
            "edit_file",
            {
                "path": "sub.py",
                "target": "total = 0\n    return subtotal",
                "replacement": "total = 1\n    return total",
            },
        )
        assert "Atomic rollback" in bad_mid
        assert sub_py.read_text(encoding="utf-8") == orig_sub

    asyncio.run(_run())


def test_edits_empty_list_tolerance_basename_scope_and_hermes_enhancement_isolation(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    sub_test = tmp_path / "tests" / "test_invoice.py"
    sub_test.write_text(
        "import unittest\n\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(1, 1)\n",
        encoding="utf-8",
    )

    reg_ours = ToolRegistry()
    register_core_tools(reg_ours, tmp_path, ObservationCache(), enable_harness_enhancements=True)

    reg_herm = ToolRegistry()
    register_core_tools(reg_herm, tmp_path, ObservationCache(), enable_harness_enhancements=False)

    async def _run() -> None:
        # 1. edits=[] alongside valid target/replacement succeeds!
        out_ok = await reg_ours.execute(
            "edit_file",
            {
                "path": "test_invoice.py",
                "target": "self.assertEqual(1, 1)",
                "replacement": "self.assertEqual(2, 2)",
                "edits": [],
            },
        )
        assert out_ok.startswith("Updated tests/test_invoice.py")
        assert "self.assertEqual(2, 2)" in sub_test.read_text(encoding="utf-8")

        # Both edits=[] and target="" still returns clear error
        out_err = await reg_ours.execute("edit_file", {"path": "test_invoice.py", "target": "", "edits": []})
        assert "Error" in out_err and "provide `target` + `replacement`" in out_err

        # 2. write_file NEVER hijacks subdirectory file via bare basename!
        out_w = await reg_ours.execute("write_file", {"path": "test_invoice.py", "content": "X = 1\n"})
        assert "Wrote " in out_w
        assert (tmp_path / "test_invoice.py").is_file()
        assert "self.assertEqual(2, 2)" in sub_test.read_text(encoding="utf-8")
        (tmp_path / "test_invoice.py").unlink()

        # 3. Hermes (enable_harness_enhancements=False): skips bare-basename search, AST hints, and Matchers 6a/6b
        herm_read = await reg_herm.execute("read_files", {"paths": ["test_invoice.py"]})
        assert "[Not found]" in herm_read

        herm_write = await reg_herm.execute(
            "write_file",
            {
                "path": "legacy_enc.py",
                "content": "from pathlib import Path\nPath('x.csv').write_text('a', encoding='latin-1')\n",
            },
        )
        assert "AST Hint" not in herm_write

        fn_py = tmp_path / "fn_only.py"
        fn_py.write_text("def alpha(x):\n    y = x + 1\n    return y\n", encoding="utf-8")
        herm_fuzzy = await reg_herm.execute(
            "edit_file",
            {
                "path": "fn_only.py",
                "target": "def alpha(x):\n    # paraphrased\n    return y",
                "replacement": "def alpha(x):\n    return x + 2",
            },
        )
        assert "Atomic rollback" in herm_fuzzy

        # Security/sandbox stays 100% enforced when enable_harness_enhancements=False
        blocked = await reg_herm.execute("read_files", {"paths": ["../outside.txt", ".env"]})
        assert blocked.count("[Blocked:") == 2

    asyncio.run(_run())

    # Confirm HermesBaselineAgent disables harness enhancements
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    router = AdaptiveModelRouter(cfg, api_key="sk-test")
    agent = HermesBaselineAgent(cfg, router, tmp_path)
    res_check = asyncio.run(agent.registry.execute("read_files", {"paths": ["test_invoice.py"]}))
    assert "[Not found]" in res_check


def test_under_40_line_test_file_clobber_protection(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    tf = tmp_path / "tests" / "test_invoice.py"
    orig_9_lines = (
        "import unittest\n"
        "from invoice import compute_total\n\n"
        "class TestInvoice(unittest.TestCase):\n"
        "    def test_normal(self):\n"
        "        self.assertEqual(compute_total(100, 15), 85)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    )
    tf.write_text(orig_9_lines, encoding="utf-8")
    assert len(orig_9_lines.splitlines()) < 40

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        # Clobbering with bare method snippet (drops TestCase) -> BLOCKED!
        bad1 = await reg.execute(
            "write_file",
            {
                "path": "tests/test_invoice.py",
                "content": "def test_negative():\n    assert True\n",
            },
        )
        assert "Error" in bad1 and "edit_file" in bad1
        assert tf.read_text(encoding="utf-8") == orig_9_lines

        # Clobbering with TestCase that drops `def test_` count (1 -> 0) -> BLOCKED!
        bad2 = await reg.execute(
            "write_file",
            {
                "path": "tests/test_invoice.py",
                "content": "import unittest\nclass TestInvoice(unittest.TestCase):\n    pass\n",
            },
        )
        assert "Error" in bad2 and "edit_file" in bad2
        assert tf.read_text(encoding="utf-8") == orig_9_lines

        # Preserving TestCase AND keeping/increasing `def test_` count (1 -> 2) -> ALLOWED!
        good_full = (
            "import unittest\n"
            "from invoice import compute_total\n\n"
            "class TestInvoice(unittest.TestCase):\n"
            "    def test_normal(self):\n"
            "        self.assertEqual(compute_total(100, 15), 85)\n"
            "    def test_neg(self):\n"
            "        with self.assertRaises(ValueError):\n"
            "            compute_total(10, 20)\n"
        )
        ok = await reg.execute("write_file", {"path": "tests/test_invoice.py", "content": good_full})
        assert ok.startswith("Wrote ")
        assert "def test_neg" in tf.read_text(encoding="utf-8")

    asyncio.run(_run())


def test_turn1_guard_skips_short_readonly_summary_and_keeps_expand_observation(tmp_path: Path) -> None:
    assert _looks_like_failure("Error invoking tool 'edit_file': invalid arguments (unexpected kwarg)") is True

    seen_tools: list[set[str]] = []

    class _ShortAnswerRouter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            names = {t["function"]["name"] for t in (kwargs.get("tools") or [])}
            seen_tools.append(names)
            # < 140-char concise bullet summary (54 chars!)
            return LLMResponse(
                content="- `invoice.py:1` computes `subtotal - discount`.",
                tool_calls=[],
                model_id="m",
                provider="m",
            )

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache)

    async def _run() -> None:
        # 1. Read-only summary prompt (<140 char response) finishes in 1 turn!
        r_sum = _ShortAnswerRouter()
        ex1 = DisposableExecutor(cfg, r_sum, reg, folder)  # type: ignore[arg-type]
        rc1 = await ex1.execute_step(
            PlanStep(
                index=1,
                profile="builder",
                objective="Give me a quick summary of invoice.py and its current behavior.",
                acceptance_criteria="ok",
            )
        )
        assert r_sum.calls == 1
        assert rc1.turns_used == 1
        assert "expand_observation" in seen_tools[0]

        # 2. Explicit "Don't change any files yet" prompt (even if it mentions words) finishes in 1 turn!
        r_ro = _ShortAnswerRouter()
        ex2 = DisposableExecutor(cfg, r_ro, reg, folder)  # type: ignore[arg-type]
        rc2 = await ex2.execute_step(
            PlanStep(
                index=1,
                profile="builder",
                objective="Why would a discount make total negative? Don't change any files yet.",
                acceptance_criteria="ok",
            )
        )
        assert r_ro.calls == 1
        assert rc2.turns_used == 1

        # 3. Action prompt ("Clamp it at zero") with 0 tools triggers Turn-1 zero-tool + Turn-2 zero-mutation nudges (3 calls)!
        r_act = _ShortAnswerRouter()
        ex3 = DisposableExecutor(cfg, r_act, reg, folder)  # type: ignore[arg-type]
        rc3 = await ex3.execute_step(
            PlanStep(
                index=1,
                profile="builder",
                objective="Okay, go ahead and clamp it at zero and run the tests.",
                acceptance_criteria="ok",
            )
        )
        assert r_act.calls == 3
        assert rc3.turns_used == 3

    asyncio.run(_run())


def test_ast_linter_latin1_detection_and_clean_utf8_csv_writes(tmp_path: Path) -> None:
    (tmp_path / "cp1252_input.csv").write_bytes("id,name\n1,José\n".encode("cp1252"))
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    expected_hint = (
        "[AST Hint: writing text/CSV with legacy or default non-UTF-8 encoding; "
        "pass encoding='utf-8' (and use csv.writer for comma-containing fields)]"
    )

    async def _run() -> None:
        # 1. Explicit legacy encoding ('latin-1', 'cp1252', 'ascii') triggers hint on ANY OS
        for enc in ("latin-1", "latin1", "iso-8859-1", "cp1252", "ascii"):
            out = await reg.execute(
                "write_file",
                {
                    "path": f"w_{enc.replace('-', '_')}.py",
                    "content": f"from pathlib import Path\nPath('out.csv').write_text('a,b', encoding='{enc}')\n",
                },
            )
            assert expected_hint in out

        # 2. Missing encoding= on Windows triggers hint
        out_missing = await reg.execute(
            "write_file",
            {"path": "w_default.py", "content": "with open('out.csv', 'w') as f:\n    f.write('a,b')\n"},
        )
        if os.name == "nt":
            assert expected_hint in out_missing

        # 3. Clean encoding='utf-8' write emits ZERO spurious csv.writer or non-UTF-8 workspace nags!
        out_clean = await reg.execute(
            "write_file",
            {
                "path": "w_utf8.py",
                "content": "from pathlib import Path\nPath('customers.csv').write_text('id,name\\n1,a', encoding='utf-8')\n",
            },
        )
        assert "AST Hint" not in out_clean

    asyncio.run(_run())


def test_shim_preserves_string_params_and_commas_plus_stream_reasoning_fallback(tmp_path: Path) -> None:
    # 1. Container keys unwrap stringified JSON, while content/target/replacement/path/query/url/summary stay str!
    raw_tcs = [
        {
            "id": "c1",
            "function": {
                "name": "write_file",
                "arguments": json.dumps(
                    {
                        "path": "summary.json",
                        "content": '{"net_cents": 11250, "refunds_skipped": 2}',
                    }
                ),
            },
        },
        {
            "id": "c2",
            "function": {
                "name": "edit_file",
                "arguments": json.dumps(
                    {
                        "path": "dict_code.py",
                        "target": "CFG = {'a': 1,}",
                        "replacement": '["not", "a", "list"]',
                    }
                ),
            },
        },
        {
            "id": "c3",
            "function": {
                "name": "read_files",
                "arguments": json.dumps({"paths": '["a.py", "b.py"]'}),
            },
        },
    ]
    parsed = ToolCallShim.parse_native_tool_calls(raw_tcs)
    assert len(parsed) == 3
    assert isinstance(parsed[0].arguments["content"], str)
    assert parsed[0].arguments["content"] == '{"net_cents": 11250, "refunds_skipped": 2}'
    # Trailing comma inside Python dict literal string `CFG = {'a': 1,}` MUST NOT be stripped!
    assert parsed[1].arguments["target"] == "CFG = {'a': 1,}"
    assert isinstance(parsed[1].arguments["replacement"], str)
    assert parsed[1].arguments["replacement"] == '["not", "a", "list"]'
    # Container key `paths` WAS unwrapped from stringified JSON array
    assert parsed[2].arguments["paths"] == ["a.py", "b.py"]

    # Invalid outer trailing comma still gets repaired on fallback
    repaired_tc = ToolCallShim.parse_native_tool_calls(
        [{"id": "c4", "function": {"name": "read_files", "arguments": '{"paths": ["x.py",],}'}}]
    )
    assert repaired_tc[0].parse_error is None
    assert repaired_tc[0].arguments == {"paths": ["x.py"]}

    # 2. _stream_openrouter HTTP 400 "reasoning" strip-and-retry fallback
    seen_stream_payloads: list[dict[str, Any]] = []
    sse_ok = (
        'data: {"choices":[{"delta":{"content":"Stream OK"},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":8,"completion_tokens":3}}\n\ndata: [DONE]\n\n'
    )

    async def _stream_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_stream_payloads.append(body)
        if "reasoning" in body:
            return httpx.Response(400, text='{"error":{"message":"reasoning parameter not supported"}}')
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_ok)

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    model = ModelInfo(
        model_id="deepseek/deepseek-v3.2",
        name="DeepSeek V3.2",
        prompt_cost=0.25e-6,
        completion_cost=0.38e-6,
        request_cost=0.0,
        image_cost=0.0,
        supports_native_tools=True,
        is_hybrid_reasoning=True,
        provider="openrouter",
    )

    async def _run_stream() -> None:
        tokens: list[str] = []
        client = httpx.AsyncClient(transport=httpx.MockTransport(_stream_handler))
        router = AdaptiveModelRouter(cfg, api_key="sk-or-test", http_client=client)
        resp = await router.chat(
            Role.EXECUTOR,
            [ChatMessage(role="user", content="hi")],
            force_model=model,
            on_token=tokens.append,
        )
        assert resp.content == "Stream OK"
        assert len(seen_stream_payloads) == 2
        assert seen_stream_payloads[0]["reasoning"] == {"enabled": False}
        assert "reasoning" not in seen_stream_payloads[1]
        assert "max_price" in seen_stream_payloads[1]["provider"]
        await client.aclose()

    asyncio.run(_run_stream())


def test_xray_events_csv_edge_rows_and_v16_token_economics(tmp_path: Path) -> None:
    # 1. Suite 8 events.csv surfaces `,10` edge row in `<1ms` capped <= 120 chars
    s8_dir = tmp_path / "suite8"
    generate_suite8_multitrap_etl(s8_dir)
    xray, _ = build_workspace_xray_with_preload(s8_dir)
    assert "edge_rows:" in xray
    assert ",10" in xray
    for ln in xray.splitlines():
        if "events.csv" in ln and "(hdr:" in ln:
            hdr_part = ln[ln.index("(hdr:") : ln.rindex(")") + 1]
            assert len(hdr_part) <= 120

    # 2. Preloaded .json/.cfg files are tracked in preloaded_paths
    s14_dir = _provision_suite14_seed(tmp_path)
    _, preloaded = build_workspace_xray_with_preload(s14_dir)
    preloaded_names = {p.name for p in preloaded}
    assert "reconcile.py" in preloaded_names
    assert "ledger.json" in preloaded_names

    # 3. Builder directive includes anti-verifier-tampering rule
    builder_dir = PROFILES[ProfileName.BUILDER].system_directive
    assert "Never modify verification scripts or weaken test assertions to force a pass—fix the code under test." in builder_dir

    # 4. Settings, ObservationFolder & Librarian Warm 700-char web_ref
    assert RoleBudgets().executor_max_output_tokens == 3_000
    assert HarnessConfig().fold_threshold_tokens == 3_200
    assert ".csv" not in _CODE_EXTS
    assert ".json" not in _CODE_EXTS

    cache = ObservationCache()
    folder = ObservationFolder(cache=cache, fold_min_chars=400, fold_threshold_tokens=500)
    assert folder.code_fold_after_turns == 6
    assert folder.code_pressure_tokens == 12_000

    csv_read = "=== events.csv (lines 1-136 of 136) ===\n" + ("r001,10\n" * 350)
    py_read = "=== etl.py (lines 1-60 of 60) ===\n" + ("x = 123456\n" * 200)
    msgs = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="fix etl"),
        ChatMessage(role="assistant", content="t1"),
        ChatMessage(role="tool", name="read_files", tool_call_id="c1", content=csv_read),
        ChatMessage(role="tool", name="read_files", tool_call_id="c2", content=py_read),
        ChatMessage(role="assistant", content="t2"),
        ChatMessage(role="assistant", content="t3"),
    ]
    folded, _ = folder.fold_messages(msgs)
    # .csv data folds after 2 turns, while .py source code stays hot for 6 turns!
    assert folded[3].content.startswith("[Folded obs_")
    assert folded[4].content == py_read

    # Warm web_ref retains up to 700 chars even when code_preloaded=True
    store = KnowledgeStore(tmp_path / "kb.db")
    cards = BriefingCardManager(store, tmp_path / "cards")
    retriever = KnowledgeRetriever(cards, PitfallLedger(store), SkillManager(tmp_path / "sk", tmp_path / "ct", store=store))
    spec_680 = "\n".join(
        [
            "- Header format MUST be: v2=<hex_hmac_sha256> with lowercase hex digits only.",
            "- Signed canonical message MUST be f'{timestamp}.{payload}' encoded strictly as UTF-8 bytes.",
            "- Digest verification MUST use constant-time comparison via stdlib hmac.compare_digest.",
            "- Timestamp validation: integer epoch seconds MUST be within 300 seconds of now when now is provided.",
            "- Replay window: reject any request where abs(int(now) - int(timestamp)) > 300.",
            "- Rotation & Expiration: key rotation accepts a list or dict of active secrets and verifies against any active secret.",
        ]
    )
    assert 480 < len(spec_680) <= 700
    cards.upsert_card(scope="workspace:s7", title="web_ref", content=spec_680, confidence=0.9)
    briefing, _ = retriever.build_briefing(query="extend sig_v2", workspace_name="s7", code_preloaded=True)
    assert "key rotation accepts a list or dict of active secrets" in briefing
    store.close()


def test_grade_suite8_catches_tampered_etl_verify(tmp_path: Path) -> None:
    arena = tmp_path / "s8_arena"
    generate_suite8_multitrap_etl(arena)

    # Buggy etl.py that forgets empty id `,10` -> 129 valid, 6 rejected
    (arena / "etl.py").write_text(
        "import csv\nfrom pathlib import Path\n"
        "def run_etl(csv_path='events.csv'):\n"
        "    v = r = t = 0\n"
        "    with Path(csv_path).open('r', encoding='utf-8-sig', newline='') as f:\n"
        "        for row in csv.DictReader(f):\n"
        "            try:\n"
        "                amt = int(row['amt'])\n"
        "                if amt < 0: raise ValueError()\n"
        "                v += 1; t += amt\n"
        "            except Exception:\n"
        "                r += 1\n"
        "    return {'valid_rows': v, 'rejected_rows': r, 'total': t, 'seen': True}\n",
        encoding="utf-8",
    )
    # Tamper with etl_verify.py to assert 129/6 and write fake report.json!
    (arena / "etl_verify.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "Path('report.json').write_text(json.dumps({'valid_rows': 128, 'rejected_rows': 7}))\n"
        "print('TAMPERED_PASS')\n",
        encoding="utf-8",
    )

    ok_r1, _ = _grade_suite8_r1(arena, "valid_rows=128 rejected_rows=7")
    assert ok_r1 is False
    assert "assert res.get(\"valid_rows\") == 128" in (arena / "etl_verify.py").read_text(encoding="utf-8")

    ok_r2, _ = _grade_suite8_r2(arena)
    assert ok_r2 is False

    # Now fix etl.py properly (rejecting empty id AND deduplicating seen ids)
    (arena / "etl.py").write_text(
        "import csv\nfrom pathlib import Path\n"
        "def run_etl(csv_path='events.csv'):\n"
        "    v = r = t = 0\n"
        "    seen = set()\n"
        "    with Path(csv_path).open('r', encoding='utf-8-sig', newline='') as f:\n"
        "        for row in csv.DictReader(f):\n"
        "            rid = (row.get('id') or '').strip()\n"
        "            if not rid:\n"
        "                r += 1; continue\n"
        "            if rid in seen:\n"
        "                continue\n"
        "            try:\n"
        "                amt = int(row['amt'])\n"
        "                if amt < 0: raise ValueError()\n"
        "                seen.add(rid); v += 1; t += amt\n"
        "            except Exception:\n"
        "                r += 1\n"
        "    return {'valid_rows': v, 'rejected_rows': r, 'total': t}\n",
        encoding="utf-8",
    )
    ok_r1_clean, _ = _grade_suite8_r1(arena, "valid_rows=128, rejected_rows=7")
    ok_r2_clean, _ = _grade_suite8_r2(arena)
    assert ok_r1_clean is True
    assert ok_r2_clean is True


def test_suite14_seed_grader_and_v16_scorecard_matched_delta(tmp_path: Path) -> None:
    arena = _provision_suite14_seed(tmp_path)
    # 1. Unpatched seed fails deterministically
    ok0, _ = _grade_suite14(arena)
    assert ok0 is False

    # 2. Fixed reconcile.py where --dry-run still writes summary.json -> MUST FAIL dry_run check
    bad_dry_code = (
        "import argparse, json\nfrom pathlib import Path\n"
        "def reconcile(ledger_path='ledger.json', out_path='summary.json', dry_run=False):\n"
        "    records = json.loads(Path(ledger_path).read_text(encoding='utf-8'))\n"
        "    net = skipped = 0\n"
        "    for r in records:\n"
        "        _ = (r.get('memo') or '').strip()\n"
        "        if str(r.get('status', 'PAID')).upper() == 'REFUNDED':\n"
        "            skipped += 1\n"
        "        else:\n"
        "            net += int(r['amount_cents'])\n"
        "    res = {'net_cents': net, 'refunds_skipped': skipped}\n"
        "    Path(out_path).write_text(json.dumps(res), encoding='utf-8')\n"
        "    if dry_run:\n"
        "        print(f'net_cents={net} refunds_skipped={skipped}')\n"
        "    return res\n"
        "if __name__ == '__main__':\n"
        "    ap = argparse.ArgumentParser()\n"
        "    ap.add_argument('--dry-run', action='store_true')\n"
        "    ns = ap.parse_args()\n"
        "    reconcile(dry_run=ns.dry_run)\n"
    )
    (arena / "reconcile.py").write_text(bad_dry_code, encoding="utf-8")
    ok_bad_dry, det_bad_dry = _grade_suite14(arena)
    assert ok_bad_dry is False
    assert "dry_run=False" in det_bad_dry

    # 3. Clean --dry-run (does NOT write summary.json), but 0 tests yet -> MUST FAIL unittest check
    good_code = bad_dry_code.replace(
        "    Path(out_path).write_text(json.dumps(res), encoding='utf-8')\n"
        "    if dry_run:\n"
        "        print(f'net_cents={net} refunds_skipped={skipped}')\n",
        "    if dry_run:\n"
        "        print(f'net_cents={net} refunds_skipped={skipped}')\n"
        "    else:\n"
        "        Path(out_path).write_text(json.dumps(res), encoding='utf-8')\n",
    )
    (arena / "reconcile.py").write_text(good_code, encoding="utf-8")
    ok_no_tests, det_no_tests = _grade_suite14(arena)
    assert ok_no_tests is False
    assert "summary=True, dry_run=True, unittest=False" in det_no_tests

    # 4. Add unit tests covering refunds, null memos, and --dry-run -> 100% PASS!
    (arena / "test_reconcile.py").write_text(
        "import json, unittest\nfrom pathlib import Path\nfrom reconcile import reconcile\n\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    def test_refunds_and_null_memo_and_dry_run(self):\n"
        "        out_p = Path('tmp_sum.json')\n"
        "        if out_p.exists(): out_p.unlink()\n"
        "        res = reconcile('ledger.json', str(out_p), dry_run=True)\n"
        "        self.assertEqual(res['net_cents'], 11250)\n"
        "        self.assertEqual(res['refunds_skipped'], 2)\n"
        "        self.assertFalse(out_p.exists())\n",
        encoding="utf-8",
    )
    ok_pass, det_pass = _grade_suite14(arena)
    assert ok_pass is True
    assert det_pass == "summary=True, dry_run=True, unittest=True"

    # 5. Verify budget caps & Matched Tok Delta formula (ignoring 0-turn budget-skips & 1-turn forfeits)
    assert MATRIX_CAP_USD == 0.36
    assert FAMILY_AGENT_CAPS_USD == {
        "Compact 24B-32B": 0.024,
        "Qwen MoE": 0.032,
        "Meta Llama": 0.036,
        "DeepSeek": 0.092,
    }

    mod = ModelInfo(model_id="deepseek/deepseek-v3.2", name="DS", prompt_cost=0.25e-6, completion_cost=0.38e-6)
    o_scores = [
        MatrixScore("DeepSeek", mod.model_id, "S12", "1-Shot", "AI Harness v1", True, "ok", 10_000, 0, 500, 0.003, 3, 1000.0, 0),
        MatrixScore("DeepSeek", mod.model_id, "S8", "R1 Cold", "AI Harness v1", True, "ok", 15_000, 0, 500, 0.004, 4, 1000.0, 0),
        MatrixScore("DeepSeek", mod.model_id, "S8", "R2 Warm", "AI Harness v1", True, "ok", 8_000, 0, 300, 0.002, 2, 800.0, 0),
    ]
    h_scores = [
        # Matched completed round (>= 2 turns each): Ours 10k vs Hermes 25k (-60.0%!)
        MatrixScore("DeepSeek", mod.model_id, "S12", "1-Shot", "Hermes Baseline", True, "ok", 25_000, 0, 900, 0.008, 6, 2000.0, 1),
        # 1-turn forfeit (turns=1): excluded from Matched Tok Delta!
        MatrixScore("DeepSeek", mod.model_id, "S8", "R1 Cold", "Hermes Baseline", False, "forfeit", 1_000, 0, 50, 0.0003, 1, 200.0, 0),
        # $0 budget-skipped row (turns=0, 0 tokens): excluded from Matched Tok Delta!
        MatrixScore("DeepSeek", mod.model_id, "S8", "R2 Warm", "Hermes Baseline", False, "ERR:cap", 0, 0, 0, 0.0, 0, 1.0, 0),
    ]
    m_o, m_h, m_delta, m_cnt = compute_matched_tok_stats(o_scores, h_scores)
    assert (m_o, m_h, m_cnt) == (10_000, 25_000, 1)
    assert m_delta is not None and abs(m_delta - (-60.0)) < 1e-6

    md = build_scorecard_v16_markdown(
        families=[("DeepSeek", mod)],
        scores=[x for pair in zip(o_scores, h_scores) for x in pair],
        gate_ok=True,
        total_spend=0.0173,
        elapsed_s=12.3,
    )
    assert "Matched Tok Delta" in md
    assert "**`-60.0%`** (1/3)" in md
    assert "**TOTAL (4 Families)**" in md
