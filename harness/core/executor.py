"""Disposable-Scratchpad Executor loop.

Each step runs in a fresh, isolated message context containing ONLY:
  - Step Brief & Acceptance Criteria
  - Specialist Profile's scoped tool subset
  - Targeted Knowledge slice (Briefing Cards, Pitfalls, Skill index)
After completion, it distills the outcome into a compact StepReceipt (~250 tokens)
and discards the entire noisy scratchpad.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.config.settings import HarnessConfig
from harness.context.budget import TokenBudgetAccountant, estimate_messages_tokens
from harness.context.folder import ObservationFolder
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName, get_profile
from harness.router.models import ChatMessage, Role
from harness.router.router import AdaptiveModelRouter
from harness.telemetry.tracker import TelemetryTracker, TurnRecord
from harness.tools.registry import ToolRegistry


@dataclass
class ToolEvent:
    """Recorded tool call outcome (used by Librarian for failure-to-pitfall mining)."""

    tool_name: str
    arguments: dict[str, Any]
    output: str
    failed: bool


@dataclass
class StepReceipt:
    """Compact distilled result returned after discarding the Executor scratchpad."""

    step_index: int
    profile: str
    objective: str
    summary: str
    facts_learned: list[str] = field(default_factory=list)
    pitfalls: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    turns_used: int = 0
    peak_context_tokens: int = 0
    folded_tokens_saved: int = 0
    scratchpad_discarded: bool = True
    tool_events: list[ToolEvent] = field(default_factory=list)

    def format_compact(self, max_chars: int = 1000) -> str:
        """Render receipt compactly (<~250 tokens) for Planner/next step."""
        lines = [f"Step {self.step_index} [{self.profile}]: {self.summary}"]
        if self.facts_learned:
            lines.append("  Facts: " + "; ".join(self.facts_learned[:5]))
        if self.pitfalls:
            lines.append("  Pitfalls: " + "; ".join(self.pitfalls[:3]))
        if self.artifacts:
            lines.append("  Artifacts: " + ", ".join(self.artifacts[:5]))
        text = "\n".join(lines)
        return text[:max_chars] + ("..." if len(text) > max_chars else "")


def _is_active_ast_bug_line(line: str) -> bool:
    low = line.lower()
    return "[ast bug warning:" in low or "[ast warning: undefined name " in low


def _looks_like_failure(output: str) -> bool:
    low = output.lower()
    if low.startswith(("error:", "error (", "error executing", "error invoking tool", "blocked:", "blocked (", "atomic rollback")):
        return True
    if "[exit=" in low and "[exit=0]" not in low:
        return True
    return False


_WEB_INTENT_RE = re.compile(
    r"\b(?:web|search|online|internet|http|https|url|urls|rfc|spec|specification|documentation|fetch|lookup|web_search|web_fetch)\b",
    re.IGNORECASE,
)
_BROWSER_INTENT_RE = re.compile(
    r"\b(?:browser|playwright|navigate|click|screenshot|fill\s+form|open\s+page|browser_open|browser_snapshot|browser_act|aria\s+snapshot)\b",
    re.IGNORECASE,
)
_EXPLICIT_WEB_RE = re.compile(r"\b(?:web_search|web_fetch|search the web|fetch all|safely web_fetch)\b", re.IGNORECASE)
_READONLY_INTENT_RE = re.compile(
    r"(?:"
    r"(?:don't|do not|without)\s+(?:change|changing|modify|modifying|edit|editing|touch|touching)\s+(?:any\s+)?(?:files?|code|anything|workspace)"
    r"|(?:don't|do not)\s+(?:change|modify|edit)\s+anything"
    r"|no\s+file\s+changes|make\s+no\s+edits|no\s+edits\s+yet|read-only"
    r"|quick\s+summary|summary\s+of|\bsummarize\b|explain\s+why"
    r")",
    re.IGNORECASE,
)
_ACTION_INTENT_RE = re.compile(
    r"\b(?:fix|patch|edit|update|write|create|implement|extend|clamp|raise|add|refactor|deduplicate)\b",
    re.IGNORECASE,
)
_RUN_SCRIPT_REQ_RE = re.compile(r"\b(?:re-?run|execute|run)\s+([A-Za-z0-9_./\\-]+\.py)\b", re.IGNORECASE)
_UNITTEST_REQ_RE = re.compile(
    r"\b(?:add|write|include|create|update)\b[^.?!]{0,60}\b(?:unittest|unit\s+tests?)\b",
    re.IGNORECASE,
)
_FILE_LINE_CITE_RE = re.compile(r"\b[\w./\\-]+\.[A-Za-z0-9]+:\d+\b")
_BULLET_LINE_RE = re.compile(r"(?:^|\n)\s*(?:[-*•])\s+\S")
_PREF_SECTION_HEADER = "[Active User Preferences — Must Follow]"


def _extract_active_user_preferences(knowledge_slice: str) -> str:
    if not knowledge_slice or _PREF_SECTION_HEADER not in knowledge_slice:
        return ""
    start = knowledge_slice.index(_PREF_SECTION_HEADER) + len(_PREF_SECTION_HEADER)
    rest = knowledge_slice[start:].lstrip("\r\n")
    end = rest.find("\n\n")
    block = rest[:end] if end != -1 else rest
    return block.strip()


def _should_mount_web(objective: str, knowledge_slice: str) -> bool:
    """Only mount `web` schemas upfront when web intent is present and not already cached."""
    text = objective or ""
    if not _WEB_INTENT_RE.search(text):
        return False
    has_web_ref = "web_ref (" in (knowledge_slice or "")
    if has_web_ref and not _EXPLICIT_WEB_RE.search(text):
        return False
    return True


class DisposableExecutor:
    """Runs one PlanStep in a fresh isolated scratchpad and discards it on return."""

    def __init__(
        self,
        config: HarnessConfig,
        router: AdaptiveModelRouter,
        registry: ToolRegistry,
        folder: ObservationFolder,
        telemetry: TelemetryTracker | None = None,
    ) -> None:
        self.config = config
        self.router = router
        self.registry = registry
        self.folder = folder
        self.telemetry = telemetry

    async def execute_step(
        self,
        step: PlanStep,
        knowledge_slice: str = "",
        prior_receipts: list[StepReceipt] | None = None,
        on_token: Callable[[str], None] | None = None,
        on_tool_event: Callable[[str], None] | None = None,
    ) -> StepReceipt:
        profile = get_profile(step.profile)
        # Fresh isolated scratchpad — zero bleed from previous steps!
        self.registry.current_objective = step.objective  # type: ignore[attr-defined]
        self.registry.unmount_lazy_groups()
        # Conditional lazy mounting: only mount `web`/`browser`/`mcp:*` when prompt genuinely needs them,
        # and auto-mount `compiled` whenever graduated 1-call tools exist!
        if _should_mount_web(step.objective, knowledge_slice) and "web" in self.registry.available_groups():
            self.registry.mount_group("web")
        if _BROWSER_INTENT_RE.search(step.objective or "") and "browser" in self.registry.available_groups():
            self.registry.mount_group("browser")
        mcp_mgr = getattr(self, "mcp_manager", None)
        if mcp_mgr is not None:
            mcp_mgr.auto_mount_for_query(step.objective, self.registry)
        if "compiled" in self.registry.available_groups():
            self.registry.mount_group("compiled")
        budget = TokenBudgetAccountant(profile.max_context_tokens)

        # Keep system message 100% static across turns/rounds for maximum KV prompt-cache hits!
        active_pref_lines = _extract_active_user_preferences(knowledge_slice)
        user_parts: list[str] = []
        if knowledge_slice:
            user_parts.append(f"[Workspace Context & Knowledge]\n{knowledge_slice}")
        user_parts.append(f"Task: {step.objective}")
        if active_pref_lines:
            user_parts.append(f"[Active User Preferences — Must Follow in Final Answer]\n{active_pref_lines}")
        if step.pointers:
            user_parts.append("Pointers: " + ", ".join(step.pointers))
        if prior_receipts:
            compact = "\n".join(r.format_compact() for r in prior_receipts)
            user_parts.append(f"Prior Phase Receipts:\n{compact}")

        system_msg = ChatMessage(role="system", content=profile.system_directive)
        user_msg = ChatMessage(role="user", content="\n\n".join(user_parts))
        scratchpad: list[ChatMessage] = [system_msg, user_msg]

        role = Role.VERIFIER if profile.name == ProfileName.VERIFIER else Role.EXECUTOR
        tool_events: list[ToolEvent] = []
        turns_used = 0
        step_folded_saved = 0
        folds_before_step = self.folder.total_folds
        final_summary = ""
        facts: list[str] = []
        pitfalls: list[str] = []
        artifacts: list[str] = []
        last_turn_had_failure = False
        last_turn_had_ast_bug_warning = False
        unresolved_ast_bug_files: dict[str, str] = {}
        failure_nudges_used = 0
        mutation_nudges_used = 0
        dropped_nudges_used = 0
        force_shim_for_step = False
        verify_nudges_used = 0
        pref_nudges_used = 0
        count_nudges_used = 0
        step_had_clean_mutation = False
        mutated_test_file = False
        passing_cmd_strings: list[str] = []
        passing_cmd_outputs: list[str] = []
        passing_cmd_pairs: list[tuple[str, str]] = []

        def _has_passing_unittest() -> bool:
            return any(
                (
                    ("unittest" in cmd_s.lower())
                    or ("pytest" in cmd_s.lower())
                    or bool(
                        re.search(
                            r"\bpython(?:3|\.exe)?\s+(?!-c\b)[^\n;|&]*\btest_\w+\.py\b",
                            cmd_s,
                            re.IGNORECASE,
                        )
                    )
                )
                and ("ran 0 tests" not in cmd_out.lower())
                and ("no tests ran" not in cmd_out.lower())
                for cmd_s, cmd_out in passing_cmd_pairs
            )

        def _attach_verified_metric_counts(summary_text: str) -> str:
            if not (requires_exact_counts and not active_pref_lines):
                return summary_text
            matched_pairs: list[tuple[str, str]] = []
            seen_k: set[str] = set()
            for cmd_out in reversed(passing_cmd_outputs):
                for k, v in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)=(\d+)\b", cmd_out):
                    if k.lower() == "exit":
                        continue
                    if requested_metric_keys and k not in requested_metric_keys:
                        continue
                    if k not in seen_k:
                        seen_k.add(k)
                        matched_pairs.append((k, v))
                if matched_pairs:
                    break
            if matched_pairs and any(v not in summary_text for _, v in matched_pairs):
                return summary_text + " (" + ", ".join(f"{k}={v}" for k, v in matched_pairs) + ")"
            return summary_text
        requires_exact_counts = bool(re.search(r"\breport\s+the\s+exact\b", step.objective, re.IGNORECASE))
        requested_metric_keys = re.findall(r"\b([a-z]+_[a-z0-9_]+)\b", step.objective) if requires_exact_counts else []
        is_action_step = bool(
            not _READONLY_INTENT_RE.search(step.objective) and _ACTION_INTENT_RE.search(step.objective)
        )
        can_mutate_files = bool({"write_file", "edit_file"} & set(profile.allowed_tools))
        required_scripts: list[str] = []
        for m_sc in _RUN_SCRIPT_REQ_RE.finditer(step.objective):
            sb = Path(m_sc.group(1)).name
            if sb and sb not in required_scripts:
                required_scripts.append(sb)
        requires_unittest = bool(_UNITTEST_REQ_RE.search(step.objective))
        active_pref_low = active_pref_lines.lower()
        pref_requires_file_line = "file:line" in active_pref_low
        pref_requires_bullets = "bullet" in active_pref_low
        seen_cmd_outputs: dict[tuple[str, str], int] = {}
        unchanged_cmd_streak: dict[tuple[str, str], int] = {}

        # Lock static tool schemas for the entire step so OpenRouter KV prompt cache stays hot
        def _compute_schemas() -> list[dict[str, Any]]:
            allowed_names = set(profile.allowed_tools) | self._lazy_mounted_names()
            if self.registry.get_tool("search_mcp_tools") is not None:
                allowed_names.add("search_mcp_tools")
            unmounted_extra_groups = set(self.registry.available_groups().keys()) - {"core", "web", "compiled"}
            if not unmounted_extra_groups:
                allowed_names.discard("load_capability_group")
            return self.registry.get_schemas(allowed_names=allowed_names)

        static_schemas = _compute_schemas()
        mounted_snapshot = self.registry.mounted_groups()

        for _ in range(self.config.max_executor_turns_per_step):
            turns_used += 1
            # Cache-preserving threshold folding (no mutation below threshold,
            # and never wipes active source code mid-task!)
            scratchpad, saved_now = self.folder.fold_messages(scratchpad)
            step_folded_saved += saved_now
            budget.record(f"step_{step.index}_turn_{turns_used}", scratchpad)

            if force_shim_for_step:
                try:
                    resp = await self.router.chat(
                        role=role,
                        messages=scratchpad,
                        tools=static_schemas,
                        max_tokens=self.config.budgets.executor_max_output_tokens,
                        temperature=0.2,
                        on_token=on_token,
                        force_tool_shim=True,
                    )
                except TypeError:
                    resp = await self.router.chat(
                        role=role,
                        messages=scratchpad,
                        tools=static_schemas,
                        max_tokens=self.config.budgets.executor_max_output_tokens,
                        temperature=0.2,
                        on_token=on_token,
                    )
            else:
                resp = await self.router.chat(
                    role=role,
                    messages=scratchpad,
                    tools=static_schemas,
                    max_tokens=self.config.budgets.executor_max_output_tokens,
                    temperature=0.2,
                    on_token=on_token,
                )
            if self.telemetry is not None:
                self.telemetry.record_turn(
                    TurnRecord(
                        role=role.value,
                        model_id=resp.model_id,
                        provider=resp.provider,
                        cost_usd=resp.cost_usd,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        cached_tokens=resp.cached_tokens,
                        latency_ms=resp.latency_ms,
                        used_tool_shim=resp.used_tool_shim,
                        folded_tokens_saved=saved_now,
                        step_label=f"step_{step.index}_{profile.name.value}",
                    )
                )

            if not resp.tool_calls:
                dropped_native_call = (
                    not (resp.content or "").strip()
                    and int(getattr(resp, "completion_tokens", 0) or 0) >= 40
                )
                if dropped_native_call:
                    force_shim_for_step = True
                # Turn-1 Zero-Tool Forfeit Guard (strictly action-imperative & non-readonly prompts)
                if turns_used == 1 and len(tool_events) == 0 and is_action_step:
                    t1_msg = (
                        'Your native tool call was dropped (multi-file or large tool JSON failed upstream). '
                        'Emit ONE file operation per turn—if native tool calling fails, wrap valid JSON in '
                        '<tool_call>{"name": "write_file", "arguments": {"path": "<target_file>", '
                        '"content": "<updated_code>", "overwrite": true}}</tool_call>.'
                        if dropped_native_call
                        else (
                            "Do NOT output code only in plain text—invoke the required tools "
                            "(`write_file`, `edit_file`, or `read_files`) directly on workspace files "
                            "and verify via `run_command` before answering."
                        )
                    )
                    scratchpad.append(ChatMessage(role="assistant", content=resp.content or ""))
                    scratchpad.append(ChatMessage(role="user", content=t1_msg))
                    continue
                # Turn-2+ Unresolved-Failure / [AST Bug Warning] Forfeit Guard (max 2 recovery nudges per step)
                if (
                    turns_used >= 2
                    and (last_turn_had_failure or bool(unresolved_ast_bug_files))
                    and failure_nudges_used < 2
                    and turns_used < self.config.max_executor_turns_per_step - 1
                ):
                    failure_nudges_used += 1
                    was_ast_bug = last_turn_had_ast_bug_warning or bool(unresolved_ast_bug_files)
                    last_turn_had_failure = False
                    last_turn_had_ast_bug_warning = False
                    if unresolved_ast_bug_files:
                        first_path, first_warn = next(iter(unresolved_ast_bug_files.items()))
                        nudge_msg = (
                            f"Your previous edit emitted an [AST Bug Warning] on `{first_path}` ({first_warn})—fix `{first_path}` on disk "
                            f"using `write_file(..., overwrite=True)` or `edit_file` and re-run verification (`[exit=0]`) before concluding."
                        )
                    elif was_ast_bug:
                        nudge_msg = (
                            "Your previous edit emitted an [AST Bug Warning]; fix the flagged bug on disk and re-run verification ([exit=0]) before concluding."
                        )
                    else:
                        nudge_msg = (
                            "Your previous tool call or verification failed; fix the error and confirm verification passes ([exit=0]) before concluding."
                        )
                    scratchpad.append(ChatMessage(role="assistant", content=resp.content or ""))
                    scratchpad.append(ChatMessage(role="user", content=nudge_msg))
                    continue
                # Turn-2+ Zero-Mutation Prose-Dump / Dropped-Native-Tool-Call Guard
                allowed_mut_nudges = 2 if dropped_native_call else 1
                if (
                    turns_used >= 2
                    and is_action_step
                    and can_mutate_files
                    and not step_had_clean_mutation
                    and (failure_nudges_used == 0 or dropped_native_call)
                    and mutation_nudges_used < allowed_mut_nudges
                    and turns_used < self.config.max_executor_turns_per_step
                ):
                    mutation_nudges_used += 1
                    if dropped_native_call or mutation_nudges_used == 2:
                        mut_nudge = (
                            "Your tool call was not received (large/multi-tool native call dropped or plain text emitted). "
                            'Call ONE tool right now using <tool_call>{"name": "write_file", "arguments": '
                            '{"path": "<target_file>", "content": "<updated_code>", "overwrite": true}}</tool_call> '
                            "to write the file on disk."
                        )
                    else:
                        mut_nudge = (
                            "You have not written or edited any workspace files on disk yet—call `write_file` or `edit_file` "
                            '(one file per call; if native tool calls fail, emit <tool_call>{"name": "write_file", '
                            '"arguments": {"path": "<file>", "content": "<code>", "overwrite": true}}</tool_call>) '
                            "and verify via `run_command` before concluding."
                        )
                    scratchpad.append(ChatMessage(role="assistant", content=resp.content or ""))
                    scratchpad.append(ChatMessage(role="user", content=mut_nudge))
                    continue
                # Mid-step Dropped Native Tool-Call Guard (even when step already mutated a file)
                if (
                    dropped_native_call
                    and dropped_nudges_used < 2
                    and turns_used < self.config.max_executor_turns_per_step
                ):
                    dropped_nudges_used += 1
                    scratchpad.append(ChatMessage(role="assistant", content=""))
                    scratchpad.append(
                        ChatMessage(
                            role="user",
                            content=(
                                "Your previous tool call was dropped upstream. Emit ONE tool call now using "
                                '<tool_call>{"name": "<tool_name>", "arguments": {...}}</tool_call>.'
                            ),
                        )
                    )
                    continue
                # 1-Shot Explicit Verification-Script & Unit-Test Requirement Guard
                if (
                    is_action_step
                    and can_mutate_files
                    and verify_nudges_used < 1
                    and turns_used < self.config.max_executor_turns_per_step - 1
                ):
                    unrun_scripts = [
                        sb
                        for sb in required_scripts
                        if not any(sb.lower() in cmd_s.lower() for cmd_s in passing_cmd_strings)
                    ]
                    if unrun_scripts:
                        verify_nudges_used += 1
                        target_sc = unrun_scripts[0]
                        scratchpad.append(ChatMessage(role="assistant", content=resp.content or ""))
                        scratchpad.append(
                            ChatMessage(
                                role="user",
                                content=(
                                    f"The task explicitly requires running `{target_sc}`—execute `{target_sc}` "
                                    f"via `run_command` and confirm it passes (`[exit=0]`) before concluding."
                                ),
                            )
                        )
                        continue
                    if requires_unittest:
                        if not mutated_test_file or not _has_passing_unittest():
                            verify_nudges_used += 1
                            scratchpad.append(ChatMessage(role="assistant", content=resp.content or ""))
                            scratchpad.append(
                                ChatMessage(
                                    role="user",
                                    content=(
                                        "The task explicitly requires unit tests—create or update a `test_*.py` "
                                        "`unittest.TestCase` file and run `python -m unittest` via `run_command` "
                                        "until `[exit=0]` before concluding."
                                    ),
                                )
                            )
                            continue
                # 2-Shot Active User Preference Format Check (`file:line` citations & bullet points)
                if (
                    active_pref_lines
                    and pref_nudges_used < 2
                    and turns_used < self.config.max_executor_turns_per_step
                ):
                    ans_cand = (resp.content or "").strip()
                    missing_fl = pref_requires_file_line and not bool(_FILE_LINE_CITE_RE.search(ans_cand))
                    missing_bl = pref_requires_bullets and not bool(_BULLET_LINE_RE.search(ans_cand))
                    if missing_fl or missing_bl:
                        pref_nudges_used += 1
                        scratchpad.append(ChatMessage(role="assistant", content=resp.content or ""))
                        scratchpad.append(
                            ChatMessage(
                                role="user",
                                content=(
                                    "Reformat your final answer to strictly follow [Active User Preferences — Must Follow]: "
                                    "start bullet lines with '- ' and include exact colon syntax 'filename.py:12' "
                                    "(with ':line_number', NOT '(line 12)')."
                                ),
                            )
                        )
                        continue
                final_summary = resp.content.strip() or "Completed."
                if requires_exact_counts and not active_pref_lines:
                    attached = _attach_verified_metric_counts(final_summary)
                    if attached != final_summary:
                        final_summary = attached
                    elif (
                        not re.search(r"\d", resp.content or "")
                        and count_nudges_used < 1
                        and turns_used < self.config.max_executor_turns_per_step
                    ):
                        count_nudges_used += 1
                        scratchpad.append(ChatMessage(role="assistant", content=resp.content or ""))
                        scratchpad.append(
                            ChatMessage(
                                role="user",
                                content="Include the exact requested numeric counts in your final answer.",
                            )
                        )
                        continue
                break

            assistant_tool_calls = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in resp.tool_calls
            ]
            scratchpad.append(
                ChatMessage(role="assistant", content=resp.content or "", tool_calls=assistant_tool_calls)
            )

            finished = False
            mutation_failed_this_turn = False
            turn_had_failure = False
            turn_had_ast_bug_warning = False
            turn_had_clean_mutation = False
            turn_had_passing_cmd_at_end = False
            tcs = resp.tool_calls
            i = 0

            def _is_concurrent_readonly(call: Any) -> bool:
                if call.parse_error or call.name == "finish_step":
                    return False
                spec = self.registry.get_tool(call.name)
                return spec is not None and bool(spec.read_only)

            def _fmt_progress(name: str, args: dict[str, Any], failed: bool, elapsed_s: float) -> str:
                if name == "read_files":
                    detail = f"{len(args.get('paths') or [])} file(s)"
                elif name in ("edit_file", "write_file"):
                    detail = str(args.get("path") or f"{len(args.get('files') or [])} file(s)")
                elif name == "run_command":
                    cmds = args.get("commands") or []
                    detail = str(cmds[0])[:48] if cmds else "cmd"
                else:
                    detail = ""
                status = "FAIL" if failed else "OK"
                return f"  -> {name}({detail}) [{status} {elapsed_s:.2f}s]" if detail else f"  -> {name}() [{status} {elapsed_s:.2f}s]"

            while i < len(tcs):
                if _is_concurrent_readonly(tcs[i]):
                    j = i + 1
                    while j < len(tcs) and _is_concurrent_readonly(tcs[j]):
                        j += 1
                    batch = tcs[i:j]
                    if len(batch) >= 2:
                        tb0 = time.perf_counter()
                        outputs = await asyncio.gather(
                            *(self.registry.execute(c.name, c.arguments) for c in batch)
                        )
                        dt = time.perf_counter() - tb0
                        for c, output in zip(batch, outputs):
                            is_f = _looks_like_failure(output)
                            if is_f:
                                turn_had_failure = True
                            turn_had_passing_cmd_at_end = False
                            if on_tool_event is not None:
                                on_tool_event(_fmt_progress(c.name, dict(c.arguments), is_f, dt))
                            tool_events.append(
                                ToolEvent(
                                    tool_name=c.name,
                                    arguments=dict(c.arguments),
                                    output=output,
                                    failed=is_f,
                                )
                            )
                            scratchpad.append(
                                ChatMessage(
                                    role="tool",
                                    name=c.name,
                                    tool_call_id=c.call_id,
                                    content=output,
                                )
                            )
                        i = j
                        continue

                tc = tcs[i]
                i += 1
                if tc.name == "finish_step":
                    cand_sum = str(tc.arguments.get("summary") or "").strip()
                    # Guard A: unresolved [AST Bug Warning] on disk
                    if (
                        bool(unresolved_ast_bug_files)
                        and failure_nudges_used < 2
                        and turns_used < self.config.max_executor_turns_per_step - 1
                    ):
                        failure_nudges_used += 1
                        first_path, first_warn = next(iter(unresolved_ast_bug_files.items()))
                        block_msg = (
                            f"Blocked finish_step: unresolved [AST Bug Warning] on `{first_path}` ({first_warn})—"
                            f"fix `{first_path}` on disk using `write_file(..., overwrite=True)` or `edit_file` "
                            f"and re-run verification (`[exit=0]`) before calling `finish_step`."
                        )
                        scratchpad.append(
                            ChatMessage(role="tool", name=tc.name, tool_call_id=tc.call_id, content=block_msg)
                        )
                        continue
                    # Guard B: required script or unittest verification
                    if (
                        is_action_step
                        and can_mutate_files
                        and verify_nudges_used < 1
                        and turns_used < self.config.max_executor_turns_per_step - 1
                    ):
                        unrun_scripts_fs = [
                            sb
                            for sb in required_scripts
                            if not any(sb.lower() in cmd_s.lower() for cmd_s in passing_cmd_strings)
                        ]
                        if unrun_scripts_fs:
                            verify_nudges_used += 1
                            target_sc = unrun_scripts_fs[0]
                            block_msg = (
                                f"Blocked finish_step: the task explicitly requires running `{target_sc}`—"
                                f"execute `{target_sc}` via `run_command` and confirm it passes (`[exit=0]`) "
                                f"before calling `finish_step`."
                            )
                            scratchpad.append(
                                ChatMessage(role="tool", name=tc.name, tool_call_id=tc.call_id, content=block_msg)
                            )
                            continue
                        if requires_unittest and (not mutated_test_file or not _has_passing_unittest()):
                            verify_nudges_used += 1
                            block_msg = (
                                "Blocked finish_step: the task explicitly requires unit tests—create or update a "
                                "`test_*.py` `unittest.TestCase` file and run `python -m unittest` via `run_command` "
                                "until `[exit=0]` (with >0 tests run) before calling `finish_step`."
                            )
                            scratchpad.append(
                                ChatMessage(role="tool", name=tc.name, tool_call_id=tc.call_id, content=block_msg)
                            )
                            continue
                    # Guard C: Active User Preferences format check
                    if (
                        active_pref_lines
                        and pref_nudges_used < 2
                        and turns_used < self.config.max_executor_turns_per_step
                    ):
                        missing_fl = pref_requires_file_line and not bool(_FILE_LINE_CITE_RE.search(cand_sum))
                        missing_bl = pref_requires_bullets and not bool(_BULLET_LINE_RE.search(cand_sum))
                        if missing_fl or missing_bl:
                            pref_nudges_used += 1
                            block_msg = (
                                "Blocked finish_step: reformat 'summary' to strictly follow "
                                "[Active User Preferences — Must Follow]: start bullet lines with '- ' "
                                "and include exact colon syntax 'filename.py:12' (with ':line_number', NOT '(line 12)')."
                            )
                            scratchpad.append(
                                ChatMessage(role="tool", name=tc.name, tool_call_id=tc.call_id, content=block_msg)
                            )
                            continue
                    final_summary = _attach_verified_metric_counts(cand_sum or "Completed.")
                    facts = [str(f) for f in (tc.arguments.get("facts_learned") or [])]
                    pitfalls = [str(p) for p in (tc.arguments.get("pitfalls") or [])]
                    artifacts = [str(a) for a in (tc.arguments.get("artifacts") or [])]
                    finished = True
                    scratchpad.append(
                        ChatMessage(
                            role="tool",
                            name=tc.name,
                            tool_call_id=tc.call_id,
                            content=f"STEP_FINISHED: {final_summary}",
                        )
                    )
                    continue

                if tc.parse_error:
                    turn_had_failure = True
                    turn_had_passing_cmd_at_end = False
                    if tc.name in ("edit_file", "write_file"):
                        mutation_failed_this_turn = True
                    err_out = f"Error: {tc.parse_error}"
                    tool_events.append(
                        ToolEvent(tool_name=tc.name, arguments={}, output=err_out, failed=True)
                    )
                    scratchpad.append(
                        ChatMessage(role="tool", name=tc.name, tool_call_id=tc.call_id, content=err_out)
                    )
                    continue

                if tc.name == "run_command" and mutation_failed_this_turn:
                    turn_had_passing_cmd_at_end = False
                    skip_out = (
                        "Skipped run_command because an earlier file edit in this turn failed; "
                        "apply the corrected edit first."
                    )
                    tool_events.append(
                        ToolEvent(
                            tool_name=tc.name,
                            arguments=dict(tc.arguments),
                            output=skip_out,
                            failed=False,
                        )
                    )
                    scratchpad.append(
                        ChatMessage(role="tool", name=tc.name, tool_call_id=tc.call_id, content=skip_out)
                    )
                    continue

                tt0 = time.perf_counter()
                output = await self.registry.execute(tc.name, tc.arguments)
                dt = time.perf_counter() - tt0
                is_failed = _looks_like_failure(output)
                if tc.name == "run_command":
                    cmd_key = "; ".join(str(c).strip() for c in (tc.arguments.get("commands") or []))
                    out_sig = output[:300]
                    sig_pair = (cmd_key, out_sig)
                    seen_cnt = seen_cmd_outputs.get(sig_pair, 0) + 1
                    seen_cmd_outputs[sig_pair] = seen_cnt
                    if seen_cnt >= 2:
                        output = (
                            output
                            + "\n[Stagnation Hint: this exact command produced the identical output twice—do NOT repeat it unchanged; "
                            "check positional argument order, hardcoded timestamps vs wall-clock time, or run the target script directly.]"
                        )
                    streak = unchanged_cmd_streak.get(sig_pair, 0) + 1
                    unchanged_cmd_streak[sig_pair] = streak
                    if is_failed and streak >= 3:
                        output = (
                            output
                            + "\n[Action Required: You ran this exact failing command 3 times with ZERO file edits in between—"
                            "stop re-running it unchanged and call `edit_file` or `write_file` now to fix the code or test fixture!]"
                        )
                    if (
                        is_failed
                        and mutated_test_file
                        and ".returncode" in output
                        and re.search(r"AssertionError:\s*[1-9]\d*\s*!=\s*0", output)
                    ):
                        output = (
                            output
                            + "\n[Subprocess CLI Exit Hint: subprocess exited with non-zero returncode "
                            "(exit=2 means argparse rejected unrecognized CLI flags in stderr; exit=1 means runtime exception in stderr!)—"
                            "NEVER change `assertEqual(..., 0)` to a non-zero number; check which CLI flags the target script defines in "
                            "`ArgumentParser` or inspect `proc.stderr`!]"
                        )
                    elif (
                        is_failed
                        and mutated_test_file
                        and ".returncode" not in output
                        and re.search(r"AssertionError:.*!=", output)
                    ):
                        output = (
                            output
                            + "\n[Test Assertion Mismatch Hint: An assertion in a test file you wrote/edited failed (`!=`)—"
                            "check whether (1) your test's input records actually trigger the invalid/malformed condition you intended "
                            "(optional fields with defaults and numeric strings like `'0.2'` are valid, and `strict=True` raises an exception "
                            "rather than skipping!), or (2) your test's hardcoded expected sum/count was miscalculated, and update `test_*.py` "
                            "before re-running unittest!]"
                        )
                    if (
                        is_failed
                        and mutated_test_file
                        and ("module '__main__' has no attribute" in output or "does not have the attribute" in output)
                    ):
                        output = (
                            output
                            + "\n[CLI Unittest Hint: `if __name__ == '__main__':` blocks cannot be tested via `__main__` "
                            "or `@patch('<module>.exit')` under `unittest`—replace mock patches with "
                            "`subprocess.run([sys.executable, str(Path(__file__).resolve().parent / '<script>.py'), '--dry-run'], "
                            "cwd=tmpdir, capture_output=True, text=True)`!]"
                        )
                    if (
                        "unittest" in cmd_key.lower()
                        and ("ran 0 tests" in output.lower() or "no tests ran" in output.lower())
                    ):
                        output = (
                            output
                            + "\n[Unittest Warning: 'Ran 0 tests' means 0 test methods were executed—"
                            "define 'def test_...(self):' methods inside a 'unittest.TestCase' class in "
                            "'test_*.py' and run 'python -m unittest discover'!]"
                        )
                    if (
                        is_failed
                        and "unittest" in cmd_key.lower()
                        and ("TestProgram.__init__" in output or "unittest.main(" in cmd_key)
                    ):
                        output = (
                            output
                            + "\n[Unittest CLI Hint: Do NOT call `unittest.main(...)` via `python -c` "
                            "(`unittest.main`'s first positional argument is `module`, not CLI flags!)—"
                            "run `python -m unittest discover -v` directly in `run_command`!]"
                        )
                if any(_is_active_ast_bug_line(ln) for ln in output.splitlines()):
                    turn_had_ast_bug_warning = True
                if is_failed:
                    turn_had_failure = True
                    turn_had_passing_cmd_at_end = False
                    if tc.name in ("edit_file", "write_file"):
                        mutation_failed_this_turn = True
                        if (
                            "protected verification script" in output.lower()
                            and unresolved_ast_bug_files
                        ):
                            output = (
                                output
                                + f"\n[Active Bug in Your Code]: Stop editing the verifier; fix "
                                f"{', '.join(unresolved_ast_bug_files.keys())} instead: "
                                f"{next(iter(unresolved_ast_bug_files.values()))}"
                            )
                else:
                    if tc.name == "run_command" and "[exit=0]" in output.lower():
                        turn_had_passing_cmd_at_end = True
                        cmd_joined = "; ".join(str(c).strip() for c in (tc.arguments.get("commands") or []))
                        passing_cmd_strings.append(cmd_joined)
                        passing_cmd_outputs.append(output)
                        passing_cmd_pairs.append((cmd_joined, output))
                    else:
                        turn_had_passing_cmd_at_end = False
                    if tc.name in ("edit_file", "write_file"):
                        unchanged_cmd_streak.clear()
                        turn_had_clean_mutation = True
                        step_had_clean_mutation = True
                        cand_paths: list[str] = []
                        if tc.arguments.get("path"):
                            cand_paths.append(str(tc.arguments["path"]))
                        for item in tc.arguments.get("files") or ():
                            if isinstance(item, dict) and item.get("path"):
                                cand_paths.append(str(item["path"]))
                        ast_bug_lines = [
                            ln.strip() for ln in output.splitlines() if _is_active_ast_bug_line(ln)
                        ]
                        for cp_str in cand_paths:
                            path_key = re.sub(r"^(?:\./)+", "", cp_str.strip().replace("\\", "/"))
                            if ast_bug_lines:
                                unresolved_ast_bug_files[path_key] = ast_bug_lines[0]
                            else:
                                unresolved_ast_bug_files.pop(path_key, None)
                            bn = Path(cp_str).name.lower()
                            if bn.startswith("test") and bn.endswith(".py") or bn.endswith("_test.py"):
                                mutated_test_file = True
                if on_tool_event is not None:
                    on_tool_event(_fmt_progress(tc.name, dict(tc.arguments), is_failed, dt))
                tool_events.append(
                    ToolEvent(
                        tool_name=tc.name,
                        arguments=dict(tc.arguments),
                        output=output,
                        failed=is_failed,
                    )
                )
                scratchpad.append(
                    ChatMessage(
                        role="tool",
                        name=tc.name,
                        tool_call_id=tc.call_id,
                        content=output,
                    )
                )
                # Refresh schemas immediately if a lazy group (e.g., MCP or browser) was mounted mid-step
                if tc.name in ("load_capability_group", "search_mcp_tools"):
                    now_mounted = self.registry.mounted_groups()
                    if now_mounted != mounted_snapshot:
                        mounted_snapshot = now_mounted
                        static_schemas = _compute_schemas()

            last_turn_had_ast_bug_warning = turn_had_ast_bug_warning
            last_turn_had_failure = (turn_had_failure and not turn_had_passing_cmd_at_end) or turn_had_ast_bug_warning
            if finished:
                break
        else:
            if not final_summary:
                final_summary = f"Reached max turns ({self.config.max_executor_turns_per_step}) for step {step.index}."

        # Explicit scratchpad teardown
        scratchpad.clear()
        self.registry.unmount_lazy_groups()

        if self.telemetry is not None:
            self.telemetry.total_steps_executed += 1
            self.telemetry.total_scratchpads_discarded += 1

        return StepReceipt(
            step_index=step.index,
            profile=profile.name.value,
            objective=step.objective,
            summary=final_summary,
            facts_learned=facts,
            pitfalls=pitfalls,
            artifacts=artifacts,
            turns_used=turns_used,
            peak_context_tokens=budget.peak_tokens,
            folded_tokens_saved=step_folded_saved,
            scratchpad_discarded=True,
            tool_events=tool_events,
        )

    def _lazy_mounted_names(self) -> set[str]:
        extra_groups = self.registry.mounted_groups() - {"core"}
        if not extra_groups:
            return set()
        avail = self.registry.available_groups()
        names: set[str] = set()
        for g in extra_groups:
            names.update(avail.get(g, []))
        return names
