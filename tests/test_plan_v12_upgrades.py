"""Plan_v12 verification tests: v11 backup, SessionThread, /undo, preferences, SSE streaming, shim & 2-strike."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import httpx

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.checkpoints import TurnCheckpointManager
from harness.context.folder import ObservationFolder
from harness.context.session import SessionThread
from harness.core.executor import DisposableExecutor, StepReceipt, ToolEvent
from harness.core.planner import PlanStep
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever, Librarian
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, Role, ToolCall
from harness.router.router import AdaptiveModelRouter
from harness.router.shim import ToolCallShim
from harness.telemetry.spend_ledger import SpendLedger
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_v11_backup_manifest_integrity() -> None:
    root = Path(__file__).resolve().parent.parent
    backup_dir = root / "backups" / "v11_clean_sweep_19of19"
    manifest_path = backup_dir / "MANIFEST.json"
    if not manifest_path.is_file():
        import pytest
        pytest.skip("Optional local backup archive not present in public checkout")
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["v11_metrics"]["pass_rate"] == "19/19"
    assert manifest["secrets_excluded"] is True
    for entry in manifest["files"]:
        fp = backup_dir / entry["path"]
        assert fp.is_file(), f"Missing backup file: {entry['path']}"
        assert ".env" not in fp.name.lower()
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == entry["sha256"]


def test_session_thread_rolling_continuity_and_bounds() -> None:
    sess = SessionThread(max_pairs=6, max_history_tokens=900, max_state_tokens=150)
    for i in range(8):
        rc = StepReceipt(
            step_index=1,
            profile="builder",
            objective=f"task {i}",
            summary=f"done {i}",
            tool_events=[
                ToolEvent(tool_name="edit_file", arguments={"path": f"mod_{i}.py"}, output="Updated", failed=False),
                ToolEvent(tool_name="run_command", arguments={"commands": [f"python -m unittest mod_{i}"]}, output="[exit=0]", failed=False),
            ],
        )
        sess.record_turn(f"user turn {i}", f"assistant answer {i}", [rc])

    assert len(sess) == 6
    rendered = sess.render()
    assert "user turn 7" in rendered
    assert "user turn 0" not in rendered
    assert "[Recent Session State]" in rendered
    assert "mod_7.py (edited)" in rendered
    assert "Last verify:" in rendered
    assert len(rendered) <= 4_300

    sess.add_system_note("User reverted turn 7 via /undo")
    assert "reverted turn 7" in sess.render()

    sess.clear()
    assert sess.render() == ""


def test_turn_checkpoints_byte_exact_undo(tmp_path: Path) -> None:
    existing = tmp_path / "billing.py"
    original_bytes = b"def total(x, d):\r\n    return x - d\r\n"
    existing.write_bytes(original_bytes)

    cp = TurnCheckpointManager(tmp_path, tmp_path / ".harness_data" / "undo")
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), checkpoints=cp)

    async def _run() -> None:
        cp.begin_turn()
        await reg.execute(
            "edit_file",
            {"path": "billing.py", "target": "return x - d", "replacement": "return max(0, x - d)"},
        )
        await reg.execute(
            "write_file",
            {"path": "temp_new.py", "content": "TEMP = 1\n"},
        )
        cp_id = cp.commit_turn()
        assert cp_id is not None
        assert b"max(0, x - d)" in existing.read_bytes()
        assert (tmp_path / "temp_new.py").is_file()

        restored = cp.undo_last()
        assert "billing.py" in restored
        assert "temp_new.py (deleted)" in restored
        assert existing.read_bytes() == original_bytes
        assert not (tmp_path / "temp_new.py").exists()

    asyncio.run(_run())


def test_user_preference_extraction_and_fresh_session_recall(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    store = KnowledgeStore(cfg.db_path)
    cards = BriefingCardManager(store, cfg.cards_dir)
    pitfalls = PitfallLedger(store)
    skills = SkillManager(cfg.skills_dir, cfg.compiled_tools_dir, store=store)
    lib = Librarian(store, cards, pitfalls, skills)

    lib.consolidate(
        user_request="Update the test, and remember I always want bullet-point summaries citing file:line.",
        receipts=[],
        workspace_name="invoice_ws",
        workspace_dir=tmp_path,
    )
    store.close()

    # Fresh session store & retriever
    store2 = KnowledgeStore(cfg.db_path)
    cards2 = BriefingCardManager(store2, cfg.cards_dir)
    pitfalls2 = PitfallLedger(store2)
    skills2 = SkillManager(cfg.skills_dir, cfg.compiled_tools_dir, store=store2)
    retriever2 = KnowledgeRetriever(cards2, pitfalls2, skills2)
    briefing, _ = retriever2.build_briefing(query="summarize this repo", workspace_name="invoice_ws")
    assert "Active User Preferences" in briefing
    assert "bullet-point summaries citing file:line" in briefing
    store2.close()


def test_shim_repairs_fenced_json_trailing_commas_and_2strike_reflection(tmp_path: Path) -> None:
    # 1. Native tool JSON with markdown fence + trailing comma
    tcs = ToolCallShim.parse_native_tool_calls(
        [{"id": "c1", "function": {"name": "read_files", "arguments": '```json\n{"paths": ["a.py"],}\n```'}}]
    )
    assert len(tcs) == 1
    assert tcs[0].parse_error is None
    assert tcs[0].arguments == {"paths": ["a.py"]}

    # 2. Fenced JSON fallback when <tool_call> tags are omitted
    cleaned, txt_calls = ToolCallShim.parse_text_tool_calls(
        'Checking file now:\n```json\n{"name": "read_files", "arguments": {"paths": ["b.py"],}}\n```'
    )
    assert len(txt_calls) == 1
    assert txt_calls[0].name == "read_files"
    assert txt_calls[0].arguments == {"paths": ["b.py"]}
    assert "```" not in cleaned

    # 3. 2-strike reflection nudge in DisposableExecutor
    seen_hints: list[str] = []

    class _ThreeTurnFailingRouter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            for m in kwargs["messages"]:
                if "2 consecutive failures" in m.content:
                    seen_hints.append(m.content)
            if self.calls <= 2:
                return LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            call_id=f"c{self.calls}",
                            name="edit_file",
                            arguments={"path": "a.py", "target": "NOPE", "replacement": "x = 1"},
                        )
                    ],
                    model_id="mock",
                    provider="mock",
                )
            return LLMResponse(content="Done.", model_id="mock", provider="mock")

    (tmp_path / "a.py").write_text("x = 0\n", encoding="utf-8")
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    cache = ObservationCache()
    folder = ObservationFolder(cache=cache)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, cache)
    ex = DisposableExecutor(cfg, _ThreeTurnFailingRouter(), reg, folder)  # type: ignore[arg-type]

    async def _run() -> None:
        step = PlanStep(index=1, profile="builder", objective="Patch a.py", acceptance_criteria="ok")
        receipt = await ex.execute_step(step)
        assert receipt.turns_used == 4

    asyncio.run(_run())


def test_router_sse_streaming_and_spend_recording(tmp_path: Path) -> None:
    sse_lines = [
        'data: {"provider":"Parasail","choices":[{"delta":{"content":"Hello "}}]}',
        'data: {"choices":[{"delta":{"content":"world!"}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4,"cost":0.000123}}',
        "data: [DONE]",
    ]
    sse_body = "\n\n".join(sse_lines) + "\n\n"

    async def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        assert body["stream"] is True
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)

    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    ledger = SpendLedger(tmp_path / "spend.db")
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
    chunks: list[str] = []

    async def _run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        router = AdaptiveModelRouter(cfg, api_key="sk-or-test", http_client=client, spend_ledger=ledger)
        resp = await router.chat(
            Role.EXECUTOR,
            [ChatMessage(role="user", content="hi")],
            force_model=model,
            on_token=chunks.append,
        )
        assert "".join(chunks) == "Hello world!"
        assert resp.content == "Hello world!"
        assert resp.prompt_tokens == 10
        assert resp.completion_tokens == 4
        assert abs(resp.cost_usd - 0.000123) < 1e-9
        assert abs(ledger.total_spend() - 0.000123) < 1e-9
        await client.aclose()

    asyncio.run(_run())
    ledger.close()
