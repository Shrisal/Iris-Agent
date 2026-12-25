"""Plan_v10 verification tests: tool-aware folding, AST signatures/linter, concurrent reads, thread-safe ledger."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.context.xray import build_workspace_xray_with_preload, extract_python_signatures
from harness.core.executor import DisposableExecutor, StepReceipt, ToolEvent
from harness.core.planner import PlanStep
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import Librarian
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, Role, ToolCall
from harness.router.pacer import TokenBucketPacer
from harness.router.router import AdaptiveModelRouter
from harness.telemetry.spend_ledger import SpendLedger
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry, ToolSpec


def test_tool_aware_code_folding_retains_read_files_source_4_turns(tmp_path: Path) -> None:
    cache = ObservationCache(persist_dir=tmp_path / "obs")
    folder = ObservationFolder(
        cache=cache,
        fold_after_turns=2,
        fold_min_chars=400,
        fold_threshold_tokens=200,
        code_fold_after_turns=4,
        code_pressure_tokens=9_000,
    )
    code_body = "=== pkg/app.py (lines 1-40 of 40) ===\n" + "\n".join(
        f"{i}: x_{i} = {i}  # payload" for i in range(1, 35)
    )
    noise_body = "=== service.log (lines 1-40 of 40) ===\n" + "\n".join(
        f"{i}: INFO log entry {i} payload" for i in range(1, 35)
    )
    assert len(code_body) < 4_000

    # After 2 assistant turns: log folds, active Python source stays RAW!
    msgs_2t = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="fix app"),
        ChatMessage(role="assistant", content="t1"),
        ChatMessage(role="tool", name="read_files", tool_call_id="c1", content=code_body),
        ChatMessage(role="tool", name="read_files", tool_call_id="c2", content=noise_body),
        ChatMessage(role="assistant", content="t2"),
        ChatMessage(role="assistant", content="t3"),
    ]
    folded_2t, _ = folder.fold_messages(msgs_2t)
    assert folded_2t[3].content == code_body
    assert folded_2t[4].content.startswith("[Folded obs_")

    # After 4 assistant turns: active Python source now folds cleanly!
    msgs_4t = msgs_2t + [
        ChatMessage(role="assistant", content="t4"),
        ChatMessage(role="assistant", content="t5"),
    ]
    folded_4t, _ = folder.fold_messages(msgs_4t)
    assert folded_4t[3].content.startswith("[Folded obs_")

    # Under extreme context pressure (>= code_pressure_tokens), code folds at fold_after_turns (2)!
    folder_pressure = ObservationFolder(
        cache=cache,
        fold_after_turns=2,
        fold_min_chars=400,
        fold_threshold_tokens=200,
        code_fold_after_turns=4,
        code_pressure_tokens=1_000,
    )
    msgs_heavy = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="x" * 4_500),
        ChatMessage(role="assistant", content="t1"),
        ChatMessage(role="tool", name="read_files", tool_call_id="c1", content=code_body),
        ChatMessage(role="assistant", content="t2"),
        ChatMessage(role="assistant", content="t3"),
    ]
    folded_heavy, _ = folder_pressure.fold_messages(msgs_heavy)
    assert folded_heavy[3].content.startswith("[Folded obs_")


def test_ast_signature_xray_and_semantic_architecture_card(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "tests").mkdir()
    ingest = tmp_path / "pkg" / "ingest.py"
    ingest.write_text(
        "def ingest(rows, strict=False):\n    return rows\n\ndef _helper():\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "utils.py").write_text(
        "class Parser:\n    def parse(self, s):\n        return s\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_ingest.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "extra_a.py").write_text("A = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "extra_b.py").write_text("B = 2\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("demo repo\n", encoding="utf-8")

    sigs = extract_python_signatures(ingest.read_text(encoding="utf-8"))
    assert "ingest(rows, strict=False)" in sigs

    xray, preloaded = build_workspace_xray_with_preload(tmp_path)
    assert "ingest(rows, strict=False)" in xray
    assert "class Parser(parse)" in xray
    assert "[Hot-File Preload]" not in xray
    assert preloaded == []

    # Semantic architecture card written by Librarian includes modified file + public AST sigs
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    store = KnowledgeStore(cfg.db_path)
    cards = BriefingCardManager(store, cfg.cards_dir)
    pitfalls = PitfallLedger(store)
    skills = SkillManager(cfg.skills_dir, cfg.compiled_tools_dir, store=store)
    lib = Librarian(store, cards, pitfalls, skills)
    receipt = StepReceipt(
        step_index=1,
        profile="builder",
        objective="Add strict mode",
        summary="Updated ingest.py",
        tool_events=[
            ToolEvent(tool_name="edit_file", arguments={"path": "pkg/ingest.py"}, output="Updated", failed=False)
        ],
    )
    lib.consolidate(
        user_request="Add strict mode",
        receipts=[receipt],
        workspace_name=tmp_path.name,
        workspace_dir=tmp_path,
    )
    arch = next(c for c in cards.list_cards() if ":architecture" in c.record_id)
    assert "pkg/ingest.py [ingest(rows, strict=False)]" in arch.content
    assert "_helper" not in arch.content
    store.close()


def test_ast_linter_warns_broken_local_import_and_duplicate_def(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "helpers.py").write_text("def real_fn():\n    return 1\n", encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        out = await reg.execute(
            "write_file",
            {
                "path": "pkg/app.py",
                "content": (
                    "from pkg.helpers import missing_fn\n"
                    "def run():\n    return 1\n"
                    "def run():\n    return 2\n"
                ),
            },
        )
        assert out.startswith("Wrote ")
        assert "[AST Hint: symbol 'missing_fn' not found in pkg/helpers.py]" in out
        assert "[AST Hint: duplicate definition 'run' in app.py" in out
        assert (tmp_path / "pkg" / "app.py").is_file()

        edit_out = await reg.execute(
            "edit_file",
            {
                "path": "pkg/app.py",
                "target": "from pkg.helpers import missing_fn",
                "replacement": "from pkg.helpers import real_fn",
            },
        )
        assert edit_out.startswith("Updated ")
        assert "missing_fn" not in edit_out
        assert "duplicate definition 'run'" in edit_out

    asyncio.run(_run())


def test_concurrent_readonly_tool_batch_preserves_order(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)

    async def slow_read(idx: int) -> str:
        await asyncio.sleep(0.08)
        return f"ITEM_{idx}"

    # Register slow_read into a read_only tool name already allowed in Explorer ("read_files")
    reg2 = ToolRegistry()
    reg2.register(
        ToolSpec(
            name="read_files",
            description="Mock slow read_files.",
            parameters={"type": "object", "properties": {"idx": {"type": "integer"}}, "required": ["idx"]},
            handler=slow_read,
            group="core",
            read_only=True,
        )
    )

    class _RFMockRouter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCall(call_id="r0", name="read_files", arguments={"idx": 0}),
                        ToolCall(call_id="r1", name="read_files", arguments={"idx": 1}),
                        ToolCall(call_id="r2", name="read_files", arguments={"idx": 2}),
                    ],
                    model_id="mock",
                    provider="mock",
                    prompt_tokens=10,
                    completion_tokens=10,
                )
            return LLMResponse(
                content="Done.",
                tool_calls=[],
                model_id="mock",
                provider="mock",
                prompt_tokens=10,
                completion_tokens=5,
            )

    executor2 = DisposableExecutor(cfg, _RFMockRouter(), reg2, folder)  # type: ignore[arg-type]

    async def _run2() -> None:
        t0 = time.perf_counter()
        step = PlanStep(
            index=1,
            profile="explorer",
            objective="Read 3 items concurrently",
            acceptance_criteria="All 3 items returned in order",
        )
        receipt = await executor2.execute_step(step)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.22
        assert [ev.output for ev in receipt.tool_events] == ["ITEM_0", "ITEM_1", "ITEM_2"]

    asyncio.run(_run2())


def test_spend_ledger_thread_safe_and_router_governor_wait(tmp_path: Path) -> None:
    ledger = SpendLedger(tmp_path / "spend.db")

    def _worker(tid: int) -> None:
        for i in range(15):
            ledger.record(
                task_id=f"t{tid}",
                model_id="m",
                prompt_tokens=10,
                completion_tokens=5,
                cost_usd=0.0001,
            )

    threads = [threading.Thread(target=_worker, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert abs(ledger.total_spend() - 0.0060) < 1e-9
    assert abs(ledger.task_spend("t0") - 0.0015) < 1e-9

    # Test AdaptiveModelRouter shared semaphore + governor_wait_ms tracking
    cfg = HarnessConfig(
        workspace_dir=tmp_path,
        data_dir=tmp_path / ".harness_data",
    )
    model = ModelInfo(
        model_id="qwen/test",
        name="Test",
        prompt_cost=0.072e-6,
        completion_cost=0.44e-6,
        request_cost=0.0,
        image_cost=0.0,
        supports_native_tools=True,
        provider="openrouter",
    )

    async def _handler(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.06)
        return httpx.Response(
            200,
            json={
                "model": "qwen/test",
                "provider": "Parasail",
                "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    async def _run_gov() -> None:
        sem = asyncio.Semaphore(1)
        pacer = TokenBucketPacer(requests_per_minute=600.0, burst_capacity=10.0)
        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        r1 = AdaptiveModelRouter(
            cfg, api_key="sk-or-test", http_client=client, spend_ledger=ledger,
            inflight_semaphore=sem, shared_pacer=pacer,
        )
        r2 = AdaptiveModelRouter(
            cfg, api_key="sk-or-test", http_client=client, spend_ledger=ledger,
            inflight_semaphore=sem, shared_pacer=pacer,
        )
        await asyncio.gather(
            r1.chat(Role.EXECUTOR, [ChatMessage(role="user", content="hi")], force_model=model),
            r2.chat(Role.EXECUTOR, [ChatMessage(role="user", content="hi")], force_model=model),
        )
        assert max(r1.governor_wait_ms, r2.governor_wait_ms) >= 35.0
        await client.aclose()

    asyncio.run(_run_gov())
    ledger.close()
