"""Unit tests for Plan_v24 upgrades: CSV 1D-string split, skip-branch mutation, force_tool_shim, assertion hint, timeouts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx

from benchmarks.run_v12_matrix import (
    ROUND_TIMEOUT_SEC,
    SUITE_TIMEOUT_SEC,
    MatrixScore,
    build_scorecard_v24_markdown,
)
from harness.config.settings import HarnessConfig
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, Role, ToolCall
from harness.router.router import AdaptiveModelRouter
from harness.tools.core_tools import _lint_python_ast
from harness.tools.registry import ToolRegistry, ToolSpec


def _lint(tmp_path: Path, filename: str, code: str) -> list[str]:
    p = tmp_path / filename
    p.write_text(code, encoding="utf-8")
    return _lint_python_ast(tmp_path, p, code)


def test_csv_1d_string_split_and_direct_string_caught(tmp_path: Path) -> None:
    mistral_bad = (
        "import csv, json\n"
        "from pathlib import Path\n"
        "def export_csv(in_path='customers_raw.json', out_path='customers.csv'):\n"
        "    rows = json.loads(Path(in_path).read_text(encoding='utf-8'))\n"
        "    lines = ['id', 'name', 'city']\n"
        "    for r in rows:\n"
        "        lines.append([r['id'], r['name'], r['city']])\n"
        "    with open(out_path, 'w', encoding='utf-8', newline='') as f:\n"
        "        writer = csv.writer(f)\n"
        "        writer.writerow(lines.pop(0))\n"
        "        writer.writerows(lines)\n"
        "        writer.writerow(['TOTAL', '', len(rows)])\n"
    )
    hints_bad = _lint(tmp_path, "export_customers.py", mistral_bad)
    assert any("mixes flat header strings" in h for h in hints_bad), hints_bad

    direct_str = (
        "import csv\n"
        "def export_csv(out_path='customers.csv'):\n"
        "    with open(out_path, 'w', encoding='utf-8', newline='') as f:\n"
        "        w = csv.writer(f)\n"
        "        w.writerow('id,name,city')\n"
    )
    hints_str = _lint(tmp_path, "export_customers.py", direct_str)
    assert any("mixes flat header strings" in h for h in hints_str), hints_str

    clean_2d = (
        "import csv\n"
        "def export_csv(rows, out_path='customers.csv'):\n"
        "    out = [['id', 'name', 'city']]\n"
        "    for r in rows:\n"
        "        out.append([r['id'], r['name'], r['city']])\n"
        "    with open(out_path, 'w', encoding='utf-8', newline='') as f:\n"
        "        w = csv.writer(f, lineterminator='\\n')\n"
        "        w.writerows(out)\n"
        "        w.writerow(['TOTAL', '', len(rows)])\n"
    )
    hints_good = _lint(tmp_path, "export_customers.py", clean_2d)
    assert not any("[AST Bug Warning:" in h for h in hints_good), hints_good


def test_skip_branch_accumulator_mutation_caught(tmp_path: Path) -> None:
    deepseek_bad = (
        "def reconcile(records):\n"
        "    net_cents = 0\n"
        "    refunds_skipped = 0\n"
        "    for r in records:\n"
        "        status = str(r.get('status', 'PAID')).upper()\n"
        "        if status == 'REFUNDED':\n"
        "            refunds_skipped += 1\n"
        "            net_cents -= int(r['amount_cents'])\n"
        "        else:\n"
        "            net_cents += int(r['amount_cents'])\n"
        "    return {'net_cents': net_cents, 'refunds_skipped': refunds_skipped}\n"
    )
    hints_bad = _lint(tmp_path, "reconcile.py", deepseek_bad)
    assert any("skip/reject branch" in h and "'refunds_skipped'" in h and "'net_cents'" in h for h in hints_bad), hints_bad

    clean_reconcile = (
        "def reconcile(records):\n"
        "    net_cents = 0\n"
        "    refunds_skipped = 0\n"
        "    for r in records:\n"
        "        status = str(r.get('status', 'PAID')).upper()\n"
        "        if status == 'REFUNDED':\n"
        "            refunds_skipped += 1\n"
        "        else:\n"
        "            net_cents += int(r['amount_cents'])\n"
        "    return {'net_cents': net_cents, 'refunds_skipped': refunds_skipped}\n"
    )
    hints_good = _lint(tmp_path, "reconcile.py", clean_reconcile)
    assert not any("[AST Bug Warning:" in h for h in hints_good), hints_good


def test_force_tool_shim_omits_native_tools_and_parses_xml(tmp_path: Path) -> None:
    captured_payloads: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '<tool_call>{"name": "read_files", "arguments": {"paths": ["a.py"]}}</tool_call>',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                "provider": "test-provider",
            },
        )

    cfg = HarnessConfig(workspace_dir=tmp_path)
    http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    router = AdaptiveModelRouter(cfg, api_key="test-key", http_client=http)
    model = ModelInfo(
        model_id="meta-llama/llama-3.3-70b-instruct",
        name="Llama 3.3",
        prompt_cost=0.1e-6,
        completion_cost=0.3e-6,
        request_cost=0.0,
        image_cost=0.0,
        supports_native_tools=True,
    )
    tools = [{"type": "function", "function": {"name": "read_files", "description": "Read", "parameters": {"type": "object"}}}]

    async def _run() -> None:
        try:
            resp = await router.chat(
                role=Role.EXECUTOR,
                messages=[ChatMessage(role="user", content="Read a.py")],
                tools=tools,
                force_model=model,
                use_pacer=False,
                force_tool_shim=True,
            )
            assert len(captured_payloads) == 1
            assert "tools" not in captured_payloads[0]
            assert resp.used_tool_shim is True
            assert len(resp.tool_calls) == 1
            assert resp.tool_calls[0].name == "read_files"
            assert resp.tool_calls[0].arguments == {"paths": ["a.py"]}
        finally:
            await http.aclose()

    asyncio.run(_run())


def test_executor_activates_force_shim_midstep_after_dropped_native_call() -> None:
    cfg = HarnessConfig(max_executor_turns_per_step=6)
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="write_file",
            description="Write",
            parameters={"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
            handler=lambda path, content="": f"Wrote {len(content)} chars to {path}.",
            group="core",
            read_only=False,
        )
    )

    seen_force_shim: list[bool] = []

    class _FakeRouter:
        def __init__(self) -> None:
            self.n = 0

        async def chat(self, *, force_tool_shim: bool = False, **kwargs) -> LLMResponse:
            self.n += 1
            seen_force_shim.append(force_tool_shim)
            if self.n == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall(call_id="c1", name="write_file", arguments={"path": "reconcile.py", "content": "x = 1\n"})],
                    model_id="m",
                    provider="p",
                )
            if self.n == 2:
                # Simulated mid-step dropped native tool call (empty content, >=40 completion tokens)
                return LLMResponse(
                    content="",
                    tool_calls=[],
                    completion_tokens=120,
                    model_id="m",
                    provider="p",
                )
            return LLMResponse(
                content="Completed with shim.",
                tool_calls=[],
                completion_tokens=10,
                model_id="m",
                provider="p",
            )

    ex = DisposableExecutor(cfg, _FakeRouter(), reg, ObservationFolder(cache=MagicMock()))  # type: ignore[arg-type]
    rc = asyncio.run(ex.execute_step(PlanStep(index=1, objective="Update reconcile.py", acceptance_criteria="ok", profile=ProfileName.BUILDER)))
    assert seen_force_shim == [False, False, True], seen_force_shim
    assert rc.turns_used == 3


def test_executor_test_assertion_arithmetic_hint_only_when_test_mutated() -> None:
    cfg = HarnessConfig(max_executor_turns_per_step=5)

    def _run_case(mutate_test: bool) -> str:
        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="write_file",
                description="Write",
                parameters={"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
                handler=lambda path, content="": f"Wrote 10 chars to {path}.",
                group="core",
                read_only=False,
            )
        )
        reg.register(
            ToolSpec(
                name="run_command",
                description="Run",
                parameters={"type": "object", "properties": {"commands": {"type": "array", "items": {"type": "string"}}}},
                handler=lambda commands: "$ python -m unittest\n[exit=1]\nAssertionError: 11250 != 10950",
                group="core",
                read_only=False,
            )
        )

        class _R:
            def __init__(self) -> None:
                self.n = 0

            async def chat(self, **kwargs) -> LLMResponse:
                self.n += 1
                if self.n == 1 and mutate_test:
                    return LLMResponse(
                        content="",
                        tool_calls=[ToolCall("c1", "write_file", {"path": "test_reconcile.py", "content": "pass"})],
                        model_id="m",
                        provider="p",
                    )
                if (self.n == 2 and mutate_test) or (self.n == 1 and not mutate_test):
                    return LLMResponse(
                        content="",
                        tool_calls=[ToolCall("c2", "run_command", {"commands": ["python -m unittest"]})],
                        model_id="m",
                        provider="p",
                    )
                return LLMResponse(content="Done.", tool_calls=[], model_id="m", provider="p")

        ex = DisposableExecutor(cfg, _R(), reg, ObservationFolder(cache=MagicMock()))  # type: ignore[arg-type]
        rc = asyncio.run(ex.execute_step(PlanStep(index=1, objective="Run tests", acceptance_criteria="ok", profile=ProfileName.BUILDER)))
        return [ev.output for ev in rc.tool_events if ev.tool_name == "run_command"][0]

    assert "[Test Assertion Mismatch Hint:" in _run_case(mutate_test=True)
    assert "[Test Assertion Mismatch Hint:" not in _run_case(mutate_test=False)


def test_v24_timeouts_and_scorecard_builder() -> None:
    assert ROUND_TIMEOUT_SEC == 240.0
    assert SUITE_TIMEOUT_SEC == 540.0
    md = build_scorecard_v24_markdown(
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
    assert "Benchmark Scorecard v24" in md
    assert "$0.024" in md and "$0.092" in md and "$0.36" in md
