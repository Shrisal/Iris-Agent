"""HarnessEngine — ties together Retrieval, Triage, Planner, Disposable Executor, and Librarian."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.checkpoints import TurnCheckpointManager
from harness.context.folder import ObservationFolder
from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor
from harness.context.session import SessionThread
from harness.context.xray import build_workspace_xray, build_workspace_xray_with_preload
from harness.tools.advanced_tools import register_advanced_tools
from harness.tools.browser_tools import register_browser_tools
from harness.tools.compiled import CompiledToolRunner
from harness.core.executor import DisposableExecutor, StepReceipt
from harness.core.planner import PlanStep, Planner
from harness.core.profiles import ProfileName
from harness.core.triage import ExecutionPath, triage_request
from harness.router.router import AdaptiveModelRouter
from harness.telemetry.tracker import TelemetryTracker
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


@dataclass
class EngineResult:
    """Final result returned by HarnessEngine.run_task()."""

    path: ExecutionPath
    answer: str
    receipts: list[StepReceipt] = field(default_factory=list)
    plan: list[PlanStep] = field(default_factory=list)
    retrieval_ms: float = 0.0
    librarian_report: dict[str, Any] | None = None


class HarnessEngine:
    """UI-agnostic agent execution engine."""

    def __init__(
        self,
        config: HarnessConfig,
        router: AdaptiveModelRouter,
        *,
        registry: ToolRegistry | None = None,
        obs_cache: ObservationCache | None = None,
        telemetry: TelemetryTracker | None = None,
        knowledge_retriever: Any | None = None,
        librarian: Any | None = None,
        redactor: SecretRedactor | None = None,
        session: SessionThread | None = None,
        checkpoints: TurnCheckpointManager | None = None,
        mcp_manager: Any | None = None,
    ) -> None:
        self.config = config
        self.router = router
        self.redactor = redactor or DEFAULT_REDACTOR
        self.session = session
        self.checkpoints = checkpoints or TurnCheckpointManager(
            config.workspace_dir,
            (config.data_dir or (config.workspace_dir / ".harness_data")) / "undo",
        )
        self.obs_cache = obs_cache or ObservationCache(persist_dir=config.obs_cache_dir)
        self.folder = ObservationFolder(
            cache=self.obs_cache,
            fold_after_turns=config.fold_after_turns,
            fold_min_chars=config.fold_min_chars,
            fold_threshold_tokens=config.fold_threshold_tokens,
        )
        self.registry = registry or ToolRegistry(redactor=self.redactor)
        # Unconditionally bind active checkpoints even when caller passed a pre-built ToolRegistry!
        self.registry.checkpoints = self.checkpoints  # type: ignore[attr-defined]
        if not self.registry.get_tool("read_files"):
            register_core_tools(
                self.registry,
                config.workspace_dir,
                self.obs_cache,
                redactor=self.redactor,
                sandbox_mode=config.sandbox_mode,
                checkpoints=self.checkpoints,
            )
        self.telemetry = telemetry or TelemetryTracker()
        self.planner = Planner(config, router, self.telemetry)
        self.executor = DisposableExecutor(config, router, self.registry, self.folder, self.telemetry)
        self.mcp_manager = mcp_manager
        self.executor.mcp_manager = mcp_manager  # type: ignore[attr-defined]
        self.knowledge_retriever = knowledge_retriever
        self.librarian = librarian
        # Layer 3: Auto-load graduated CompiledTools into lazy group "compiled"
        self.compiled_runner = CompiledToolRunner(config.compiled_tools_dir, config.workspace_dir)
        self.compiled_runner.load_all(self.registry, group="compiled")
        # Lazy Compact-ARIA Browser group (0 Turn-1 tokens when unmounted)
        if not self.registry.get_tool("browser_open"):
            self.browser_session = register_browser_tools(
                self.registry,
                config.workspace_dir,
                obs_cache=self.obs_cache,
            )
        if not self.registry.get_tool("execute_code"):
            register_advanced_tools(
                self.registry,
                config.workspace_dir,
                engine=self,
                redactor=self.redactor,
            )
        if self.mcp_manager is not None:
            self.mcp_manager.register_lazy_tools(self.registry)

    def undo_last_turn(self) -> list[str]:
        restored = self.checkpoints.undo_last()
        if restored and self.session is not None:
            self.session.add_system_note(
                f"User reverted the previous turn's file changes via /undo ({', '.join(restored)})."
            )
        return restored

    async def run_task(
        self,
        user_request: str,
        *,
        force_path: ExecutionPath | None = None,
        run_librarian: bool = False,
        await_librarian: bool = False,
        session: SessionThread | None = None,
        on_token: Callable[[str], None] | None = None,
        on_tool_event: Callable[[str], None] | None = None,
    ) -> EngineResult:
        """Execute a user request end-to-end with zero-turn local pre-retrieval."""
        active_session = session if session is not None else self.session
        self.checkpoints.begin_turn()
        # Instant <0.1ms user-preference extraction on every turn (even when run_librarian=False)
        cards_mgr = getattr(self.knowledge_retriever, "cards", None) or getattr(self.librarian, "cards", None)
        if cards_mgr is not None:
            from harness.knowledge.librarian import _extract_user_preferences

            new_prefs = _extract_user_preferences(user_request)
            if new_prefs:
                existing_lines: list[str] = []
                for c in cards_mgr.list_cards():
                    if c.scope == "global" and c.title == "user_preferences":
                        existing_lines = [ln.lstrip("- ").strip() for ln in c.content.splitlines() if ln.strip()]
                        break
                merged = list(existing_lines)
                existing_low = {ln.lower() for ln in merged}
                for pref in new_prefs:
                    if pref.lower() not in existing_low:
                        merged.append(pref)
                        existing_low.add(pref.lower())
                cards_mgr.upsert_card(
                    scope="global",
                    title="user_preferences",
                    content="\n".join(f"- {ln}" for ln in merged)[:480],
                    confidence=0.95,
                )
        # 1. Pre-execution local retrieval + Zero-Turn Workspace X-Ray (<20ms, zero LLM cost)
        briefing_parts: list[str] = []
        if active_session is not None:
            sess_text = active_session.render()
            if sess_text:
                briefing_parts.append(sess_text)
        retrieval_ms = 0.0
        hot_files: list[str] | None = None
        if self.knowledge_retriever is not None:
            for c in self.knowledge_retriever.cards.list_cards():
                if c.scope == f"workspace:{self.config.workspace_dir.name}" and ":architecture" in c.record_id:
                    if c.content.startswith("Modified: "):
                        body_no_sigs = re.sub(r"\[[^\]]*\]", "", c.content[len("Modified: "):])
                        hot_files = re.findall(r"([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+)", body_no_sigs)
                        break

        xray_text, preloaded_paths = build_workspace_xray_with_preload(
            self.config.workspace_dir,
            hot_files=hot_files,
        )
        if preloaded_paths and hasattr(self.registry, "read_files_seen"):
            self.registry.read_files_seen.update(preloaded_paths)  # type: ignore[attr-defined]

        if self.knowledge_retriever is not None:
            has_local_py = any(
                p.suffix.lower() == ".py"
                for p in self.config.workspace_dir.rglob("*.py")
                if ".harness_data" not in p.parts and ".venv" not in p.parts
            )
            try:
                kb_text, retrieval_ms = self.knowledge_retriever.build_briefing(
                    query=user_request,
                    workspace_name=self.config.workspace_dir.name,
                    max_tokens=self.config.budgets.knowledge_briefing_max_tokens,
                    has_local_py=has_local_py,
                    code_preloaded=bool(preloaded_paths),
                )
            except TypeError:
                kb_text, retrieval_ms = self.knowledge_retriever.build_briefing(
                    query=user_request,
                    workspace_name=self.config.workspace_dir.name,
                    max_tokens=self.config.budgets.knowledge_briefing_max_tokens,
                )
            if kb_text:
                briefing_parts.append(kb_text)

        if xray_text:
            briefing_parts.append(xray_text)
        if self.mcp_manager is not None:
            mcp_idx_line = self.mcp_manager.format_briefing_index()
            if mcp_idx_line:
                briefing_parts.append(mcp_idx_line)
        briefing = "\n\n".join(briefing_parts)

        # 2. Complexity triage (Cohesive single-loop FAST default vs high-bar PLANNED)
        path = force_path or triage_request(user_request)

        if path == ExecutionPath.FAST:
            self.telemetry.total_fast_path_runs += 1
            single_step = PlanStep(
                index=1,
                objective=user_request,
                acceptance_criteria="Answer the user directly and verify any changes.",
                profile=ProfileName.BUILDER,
            )
            receipt = await self.executor.execute_step(
                single_step,
                knowledge_slice=briefing,
                on_token=on_token,
                on_tool_event=on_tool_event,
            )
            result = EngineResult(
                path=path,
                answer=receipt.summary,
                receipts=[receipt],
                plan=[single_step],
                retrieval_ms=retrieval_ms,
            )
        else:
            self.telemetry.total_planned_runs += 1
            plan = await self.planner.create_plan(user_request, knowledge_briefing=briefing)
            receipts: list[StepReceipt] = []
            builder_verified = False
            for step in plan:
                # Skip redundant trailing LLM Verifier step when Builder already ran a passing check!
                if step.profile == ProfileName.VERIFIER and builder_verified:
                    continue
                receipt = await self.executor.execute_step(
                    step,
                    knowledge_slice=briefing,
                    prior_receipts=receipts,
                    on_token=on_token,
                    on_tool_event=on_tool_event,
                )
                if step.profile == ProfileName.BUILDER:
                    for ev in receipt.tool_events:
                        if ev.tool_name == "run_command" and not ev.failed and "[exit=0]" in ev.output.lower():
                            builder_verified = True
                            break
                receipts.append(receipt)
            answer = receipts[-1].summary if receipts else "No steps executed."
            if len(receipts) > 1:
                lines = [f"{r.step_index}. [{r.profile}] {r.summary}" for r in receipts]
                answer = "\n".join(lines)
            result = EngineResult(
                path=path,
                answer=answer,
                receipts=receipts,
                plan=plan,
                retrieval_ms=retrieval_ms,
            )

        self.checkpoints.commit_turn()
        if active_session is not None:
            active_session.record_turn(user_request, result.answer, result.receipts)

        # 3. Optional Layer 4 Async Librarian post-task consolidation
        if run_librarian and self.librarian is not None:
            if await_librarian:
                result.librarian_report = self.librarian.consolidate(
                    user_request=user_request,
                    receipts=result.receipts,
                    workspace_name=self.config.workspace_dir.name,
                    workspace_dir=self.config.workspace_dir,
                )
            else:
                asyncio.create_task(
                    asyncio.to_thread(
                        self.librarian.consolidate,
                        user_request=user_request,
                        receipts=result.receipts,
                        workspace_name=self.config.workspace_dir.name,
                        workspace_dir=self.config.workspace_dir,
                    )
                )

        return result
