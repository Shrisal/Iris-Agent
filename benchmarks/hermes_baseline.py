"""Hermes-style baseline agent for fair head-to-head comparison.

Uses the exact same pinned model, Billing Firewall,
temperature (0.2), arena jail, and tools — but WITHOUT:
  - Asymmetric Observation Folding (keeps full raw tool outputs in history)
  - Planner / Disposable Executor scratchpad resets
  - 4-Layer Knowledge Engine (uses only a flat MEMORY.md file)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.redactor import DEFAULT_REDACTOR
from harness.router.models import ChatMessage, Role
from harness.router.router import AdaptiveModelRouter
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry, ToolSpec
from harness.tools.web_firewall import WebFirewall


@dataclass
class BaselineResult:
    answer: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    turns: int = 0
    wall_ms: float = 0.0
    cost_usd: float = 0.0
    failed_commands: int = 0
    failed_tools: int = 0
    web_fetches: list[str] = field(default_factory=list)


class HermesBaselineAgent:
    """Flat-history ReAct agent mirroring Hermes's default memory/context pattern."""

    def __init__(
        self,
        config: HarnessConfig,
        router: AdaptiveModelRouter,
        workspace_dir: Path,
        web_firewall: WebFirewall | None = None,
        web_client=None,
        max_turns: int = 12,
    ) -> None:
        self.config = config
        self.router = router
        self.workspace_dir = workspace_dir.resolve()
        self.memory_path = self.workspace_dir / ".hermes_memory.md"
        self.max_turns = max_turns
        self.obs_cache = ObservationCache()
        self.registry = ToolRegistry(redactor=DEFAULT_REDACTOR)
        register_core_tools(
            self.registry,
            self.workspace_dir,
            self.obs_cache,
            redactor=DEFAULT_REDACTOR,
            sandbox_mode=config.sandbox_mode,
            web_firewall=web_firewall,
            web_client=web_client,
            enable_harness_enhancements=False,
        )
        # Hermes baseline always mounts web tools unconditionally
        self.registry.mount_group("web")
        # Allow tool-only models (e.g., scaledown/toolcall:free) to terminate cleanly on Hermes Baseline too
        self.registry.register(
            ToolSpec(
                name="final_answer",
                description="Return the final answer once the task is completely finished.",
                parameters={
                    "type": "object",
                    "properties": {"answer": {"type": "string", "description": "Concise final answer."}},
                    "required": ["answer"],
                },
                handler=lambda answer: f"FINAL_ANSWER: {answer}",
                group="core",
                read_only=True,
            )
        )

    async def run_task(self, user_request: str) -> BaselineResult:
        t0 = time.perf_counter()
        memory_text = self.memory_path.read_text(encoding="utf-8") if self.memory_path.is_file() else ""
        shell_label = "Windows (PowerShell)" if os.name == "nt" else "POSIX (bash/sh)"
        sys_prompt = (
            f"You are a helpful coding assistant on {shell_label}. "
            "Use the provided tools to inspect files, run commands, search the web, and solve the task. "
            "When completely done, call `final_answer` (or reply with a concise final answer)."
        )
        if memory_text:
            sys_prompt += f"\n\nMEMORY.md:\n{memory_text}"

        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=sys_prompt),
            ChatMessage(role="user", content=user_request),
        ]
        # Exclude harness-only finish_step/expand_observation to match standard flat agent
        allowed = {"read_files", "search_files", "write_file", "edit_file", "run_command", "web_search", "web_fetch", "final_answer"}
        schemas = self.registry.get_schemas(allowed_names=allowed)

        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        cost_usd = 0.0
        turns = 0
        failed_cmds = 0
        failed_tools = 0
        web_fetches: list[str] = []
        answer = ""

        for _ in range(self.max_turns):
            turns += 1
            resp = await self.router.chat(
                role=Role.EXECUTOR,
                messages=messages,
                tools=schemas,
                max_tokens=1500,
                temperature=0.2,
            )
            prompt_tokens += resp.prompt_tokens
            cached_tokens += resp.cached_tokens
            completion_tokens += resp.completion_tokens
            cost_usd += resp.cost_usd

            if not resp.tool_calls:
                answer = resp.content.strip()
                break

            assistant_tcs = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in resp.tool_calls
            ]
            messages.append(ChatMessage(role="assistant", content=resp.content or "", tool_calls=assistant_tcs))

            done = False
            for tc in resp.tool_calls:
                if tc.name == "final_answer":
                    answer = str(tc.arguments.get("answer") or "Completed.").strip()
                    done = True
                    continue
                if tc.parse_error:
                    failed_tools += 1
                    messages.append(
                        ChatMessage(role="tool", name=tc.name, tool_call_id=tc.call_id, content=f"Error: {tc.parse_error}")
                    )
                    continue
                if tc.name == "web_fetch":
                    web_fetches.append(str(tc.arguments.get("url", "")))
                # Flat history: raw full tool outputs stay permanently in `messages`!
                output = await self.registry.execute(tc.name, tc.arguments)
                low_out = output.lower()
                is_cmd_fail = tc.name == "run_command" and "[exit=" in low_out and "[exit=0]" not in low_out
                if is_cmd_fail:
                    failed_cmds += 1
                if is_cmd_fail or low_out.startswith(
                    ("error:", "error (", "error invoking tool", "error executing", "blocked:", "blocked (", "atomic rollback")
                ):
                    failed_tools += 1
                messages.append(
                    ChatMessage(role="tool", name=tc.name, tool_call_id=tc.call_id, content=output)
                )
            if done:
                break
        else:
            answer = f"Reached max turns ({self.max_turns})."

        # Minimal flat MEMORY.md note (mirroring Hermes flat memory append)
        if answer and not answer.startswith("Reached max turns"):
            existing = self.memory_path.read_text(encoding="utf-8") if self.memory_path.is_file() else ""
            snippet = f"\n- Task: {user_request[:120]}\n  Outcome: {answer[:200]}\n"
            self.memory_path.write_text((existing + snippet)[-2000:], encoding="utf-8")

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return BaselineResult(
            answer=answer,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            turns=turns,
            wall_ms=wall_ms,
            cost_usd=cost_usd,
            failed_commands=failed_cmds,
            failed_tools=failed_tools,
            web_fetches=web_fetches,
        )
