"""Phase 3 verification: triage, Planner, Disposable-Scratchpad Executor, Profiles & Pacer."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.core.engine import HarnessEngine
from harness.core.triage import ExecutionPath, triage_request
from harness.router.models import LLMResponse, Role, ToolCall
from harness.router.pacer import TokenBucketPacer
from harness.telemetry.tracker import TelemetryTracker
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_triage_fast_vs_planned() -> None:
    assert triage_request("What is Python?") == ExecutionPath.FAST
    assert triage_request("List files in src") == ExecutionPath.FAST
    assert triage_request("Diagnose why the test suite is failing and fix the root cause") == ExecutionPath.FAST
    assert triage_request("1. Read PLAN.md\n2. Build router\n3. Run pytest") == ExecutionPath.PLANNED


def test_planner_and_disposable_executor_discard_scratchpads(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("secret_marker_in_step_1 " + ("X" * 900), encoding="utf-8")
    cfg = HarnessConfig(workspace_dir=tmp_path, fold_after_turns=2, fold_min_chars=200)
    obs_cache = ObservationCache()
    folder = ObservationFolder(obs_cache, fold_after_turns=2, fold_min_chars=200)
    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, obs_cache)
    telemetry = TelemetryTracker()

    seen_prompts: list[tuple[str, str]] = []

    class FakeRouter:
        last_notice = None

        async def chat(self, role, messages, tools=None, max_tokens=1024, temperature=0.2, **kwargs):
            joined = "\n".join(m.content for m in messages)
            seen_prompts.append((role.value, joined))
            if role == Role.PLANNER:
                # Planner must NOT receive raw tool schemas!
                assert tools is None
                return LLMResponse(
                    content='[{"objective": "Read note.txt", "acceptance_criteria": "Note read", "profile": "explorer"}, {"objective": "Verify summary", "acceptance_criteria": "Summary checked", "profile": "verifier"}]',
                    model_id="fake/free:free",
                    provider="openrouter",
                    prompt_tokens=120,
                    completion_tokens=60,
                )
            if role == Role.EXECUTOR:
                # Step 1 Explorer: read_files on first turn, finish_step on second turn
                if not any(m.role == "tool" for m in messages):
                    return LLMResponse(
                        content="",
                        model_id="fake/free:free",
                        provider="openrouter",
                        tool_calls=[ToolCall("c1", "read_files", {"paths": ["note.txt"]})],
                        prompt_tokens=150,
                        completion_tokens=20,
                    )
                return LLMResponse(
                    content="",
                    model_id="fake/free:free",
                    provider="openrouter",
                    tool_calls=[ToolCall("c2", "finish_step", {"summary": "Read note.txt successfully.", "facts_learned": ["note.txt exists"]})],
                    prompt_tokens=200,
                    completion_tokens=25,
                )
            # Verifier step: MUST NOT carry the bulky raw X*900 output from step 1 scratchpad!
            assert ("X" * 500) not in joined
            assert "Read note.txt successfully." in joined
            return LLMResponse(
                content="",
                model_id="fake/free:free",
                provider="openrouter",
                tool_calls=[ToolCall("c3", "finish_step", {"summary": "Verified receipt from step 1."})],
                prompt_tokens=160,
                completion_tokens=20,
            )

    engine = HarnessEngine(
        cfg,
        FakeRouter(),  # type: ignore[arg-type]
        registry=reg,
        obs_cache=obs_cache,
        telemetry=telemetry,
    )

    async def _run() -> None:
        res = await engine.run_task(
            "Investigate note.txt and then verify the summary cleanly",
            force_path=ExecutionPath.PLANNED,
        )
        assert len(res.plan) == 2
        assert len(res.receipts) == 2
        assert all(r.scratchpad_discarded for r in res.receipts)
        assert telemetry.total_scratchpads_discarded == 2
        assert telemetry.total_planned_runs == 1

    asyncio.run(_run())


def test_token_bucket_pacer() -> None:
    pacer = TokenBucketPacer(requests_per_minute=600.0, burst_capacity=2.0)

    async def _run() -> None:
        t0 = time.perf_counter()
        await pacer.acquire()
        await pacer.acquire()
        waited = await pacer.acquire()  # Should wait ~0.1s
        elapsed = time.perf_counter() - t0
        assert waited >= 0.05
        assert elapsed >= 0.05

    asyncio.run(_run())
