"""Unit tests for Plan_v25 upgrades: unittest CLI mock pitfalls, contradictory nested-if, router retries & cooldown recovery."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from benchmarks.run_v12_matrix import MatrixScore, build_scorecard_v25_markdown
from harness.config.settings import HarnessConfig
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.router.catalog import CatalogReport
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, Role, ToolCall
from harness.router.router import AdaptiveModelRouter, RouterExhaustedError
from harness.tools.core_tools import _lint_python_ast
from harness.tools.registry import ToolRegistry, ToolSpec


def _lint(tmp_path: Path, filename: str, code: str) -> list[str]:
    p = tmp_path / filename
    p.write_text(code, encoding="utf-8")
    return _lint_python_ast(tmp_path, p, code)


def test_unittest_cli_mock_pitfalls_caught_and_clean_passes(tmp_path: Path) -> None:
    (tmp_path / "reconcile.py").write_text(
        "def reconcile():\n    return {'net_cents': 0}\n",
        encoding="utf-8",
    )
    bad_main = (
        "import unittest\n"
        "class TestRec(unittest.TestCase):\n"
        "    def test_dry(self):\n"
        "        m = __import__('__main__')\n"
        "        self.assertIsNotNone(m.parser)\n"
    )
    hints_main = _lint(tmp_path, "test_reconcile.py", bad_main)
    assert any("'__main__' is the unittest runner module" in h for h in hints_main), hints_main

    bad_patch = (
        "import unittest\n"
        "from unittest.mock import patch\n"
        "class TestRec(unittest.TestCase):\n"
        "    @patch('reconcile.exit')\n"
        "    def test_dry(self, mock_exit):\n"
        "        self.assertTrue(True)\n"
    )
    hints_patch = _lint(tmp_path, "test_reconcile.py", bad_patch)
    assert any("'__main__' is the unittest runner module" in h for h in hints_patch), hints_patch

    clean_test = (
        "import subprocess, sys, unittest\n"
        "from pathlib import Path\n"
        "from unittest.mock import patch\n"
        "class TestRec(unittest.TestCase):\n"
        "    @patch('builtins.print')\n"
        "    def test_dry(self, mock_print):\n"
        "        p = Path(__file__).resolve().parent / 'reconcile.py'\n"
        "        r = subprocess.run([sys.executable, str(p), '--dry-run'], capture_output=True, text=True)\n"
        "        self.assertEqual(r.returncode, 0)\n"
    )
    hints_clean = _lint(tmp_path, "test_reconcile.py", clean_test)
    assert not any("[AST Bug Warning:" in h for h in hints_clean), hints_clean


def test_contradictory_nested_if_caught_and_reassigned_not_flagged(tmp_path: Path) -> None:
    bad = (
        "def reconcile(records):\n"
        "    net_cents = 0\n"
        "    for r in records:\n"
        "        status = str(r.get('status', 'PAID')).upper()\n"
        "        if status == 'REFUNDED':\n"
        "            if status != 'REFUNDED':\n"
        "                net_cents += int(r['amount_cents'])\n"
        "    return net_cents\n"
    )
    hints = _lint(tmp_path, "reconcile.py", bad)
    assert any("contradictory nested 'if'" in h for h in hints), hints

    ok = (
        "def check(records):\n"
        "    out = 0\n"
        "    for r in records:\n"
        "        status = r['status']\n"
        "        if status == 'REFUNDED':\n"
        "            status = r.get('next_status', 'PAID')\n"
        "            if status != 'REFUNDED':\n"
        "                out += 1\n"
        "    return out\n"
    )
    hints_ok = _lint(tmp_path, "check.py", ok)
    assert not any("contradictory nested 'if'" in h for h in hints_ok), hints_ok


def test_executor_cli_unittest_hint_when_test_mutated() -> None:
    cfg = HarnessConfig(max_executor_turns_per_step=4)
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
            handler=lambda commands: "$ python -m unittest\n[exit=1]\nAttributeError: module '__main__' has no attribute 'parser'",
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
                return LLMResponse(content="", tool_calls=[ToolCall("c1", "write_file", {"path": "test_reconcile.py", "content": "pass"})], model_id="m", provider="p")
            if self.n == 2:
                return LLMResponse(content="", tool_calls=[ToolCall("c2", "run_command", {"commands": ["python -m unittest"]})], model_id="m", provider="p")
            return LLMResponse(content="Done.", tool_calls=[], model_id="m", provider="p")

    ex = DisposableExecutor(cfg, _R(), reg, ObservationFolder(cache=MagicMock()))  # type: ignore[arg-type]
    rc = asyncio.run(ex.execute_step(PlanStep(index=1, objective="Run tests", acceptance_criteria="ok", profile=ProfileName.BUILDER)))
    run_out = [ev.output for ev in rc.tool_events if ev.tool_name == "run_command"][0]
    assert "[CLI Unittest Hint:" in run_out


def test_router_retries_524_and_http200_error_and_recovers_pinned_cooldown(tmp_path: Path) -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(524, text="cloudflare timeout")
        if calls == 2:
            return httpx.Response(200, json={"error": {"code": 502, "message": "upstream blip"}})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "provider": "test-provider",
            },
        )

    model = ModelInfo(
        model_id="meta-llama/llama-3.3-70b-instruct",
        name="Llama 3.3",
        prompt_cost=0.1e-6,
        completion_cost=0.3e-6,
        request_cost=0.0,
        image_cost=0.0,
        supports_native_tools=True,
    )
    cfg = HarnessConfig(
        workspace_dir=tmp_path,
        enable_ollama_fallback=False,
        preferred_model_id=model.model_id,
        max_retries=3,
        retry_backoff_secs=(0.0,),
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    router = AdaptiveModelRouter(cfg, api_key="k", http_client=http)
    router.seed_catalog(CatalogReport(qualifying_models=[model], shortlists={Role.EXECUTOR: [model]}))

    async def _run() -> None:
        try:
            # 1. Transient non-policy cooldown cleared on pinned model
            router.cooldowns.mark_cooldown(model.model_id, 0.05, "HTTP 502 provider overload")
            resp = await router.chat(
                role=Role.EXECUTOR,
                messages=[ChatMessage(role="user", content="hi")],
                use_pacer=False,
            )
            assert resp.content == "OK"
            assert calls == 3
        finally:
            await http.aclose()

    asyncio.run(_run())


def test_build_scorecard_v25_markdown() -> None:
    md = build_scorecard_v25_markdown(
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
    assert "Benchmark Scorecard v25" in md
