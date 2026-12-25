"""Lazy advanced tools: `delegate_task` (budget-sliced subagents) & `execute_code`."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor
from harness.tools.registry import ToolRegistry, ToolSpec

_SAFE_SUBPROCESS_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "PATHEXT",
    "COMSPEC",
    "HOME",
    "USERPROFILE",
    "TEMP",
    "TMP",
    "PYTHONIOENCODING",
)


def _scrubbed_env() -> dict[str, str]:
    return {k: os.environ[k] for k in _SAFE_SUBPROCESS_KEYS if k in os.environ}


def register_advanced_tools(
    registry: ToolRegistry,
    workspace_dir: Path,
    *,
    engine: Any | None = None,
    redactor: SecretRedactor | None = None,
) -> None:
    """Register `delegate_task` and `execute_code` under lazy group `advanced` (0 Turn-1 tokens)."""
    ws = Path(workspace_dir).resolve()
    scrub = redactor or DEFAULT_REDACTOR

    async def _execute_code(code: str, timeout_sec: float = 15.0) -> str:
        snippet = (code or "").strip()
        if not snippet:
            return "Error: code cannot be empty."
        timeout = max(1.0, min(float(timeout_sec), 60.0))
        with tempfile.NamedTemporaryFile("w", suffix=".py", dir=str(ws), delete=False, encoding="utf-8") as fh:
            fh.write(snippet)
            script_path = Path(fh.name)
        try:
            proc = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, str(script_path)],
                cwd=str(ws),
                env=_scrubbed_env(),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
            out = scrub.redact_text(out.strip())[:6000]
            return f"[exit={proc.returncode}]\n{out}" if out else f"[exit={proc.returncode}]"
        except subprocess.TimeoutExpired:
            return f"Error: execute_code timed out after {timeout:.0f}s."
        finally:
            try:
                script_path.unlink()
            except OSError:
                pass

    async def _delegate_task(tasks: list[str], budget_share: float = 0.25) -> str:
        cleaned = [str(t).strip() for t in (tasks or []) if str(t).strip()][:3]
        if not cleaned:
            return "Error: provide 1-3 read-only sub-tasks in `tasks`."
        if engine is None:
            return "Error: delegate_task requires an active HarnessEngine."

        from harness.core.planner import PlanStep
        from harness.core.profiles import ProfileName

        parent_cap = float(getattr(engine.config, "single_task_cap_usd", 0.05))
        share = max(0.05, min(float(budget_share), 0.75))
        slice_cap = round((parent_cap * share) / len(cleaned), 5)

        async def _run_one(idx: int, objective: str) -> str:
            step = PlanStep(
                index=idx + 1,
                objective=objective,
                acceptance_criteria="Read-only exploration; return concise findings.",
                profile=ProfileName.EXPLORER,
            )
            receipt = await engine.executor.execute_step(step)
            return f"[Subagent {idx + 1} | budget_slice=${slice_cap:.5f}]\n{receipt.format_compact(max_chars=900)}"

        results = await asyncio.gather(*(_run_one(i, obj) for i, obj in enumerate(cleaned)), return_exceptions=True)
        lines: list[str] = []
        for idx, res in enumerate(results):
            if isinstance(res, Exception):
                lines.append(f"[Subagent {idx + 1} | ERROR] {scrub.redact_text(str(res))}")
            else:
                lines.append(str(res))
        return "\n\n".join(lines)

    registry.register(
        ToolSpec(
            name="execute_code",
            description="Run a short Python orchestration snippet inside the workspace sandbox with scrubbed env.",
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute inside the workspace."},
                    "timeout_sec": {"type": "number", "description": "Timeout seconds (default 15, max 60)."},
                },
                "required": ["code"],
            },
            handler=_execute_code,
            group="advanced",
            read_only=False,
        )
    )
    registry.register(
        ToolSpec(
            name="delegate_task",
            description="Fan out up to 3 concurrent read-only Explorer subagents with budget-sliced receipts.",
            parameters={
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "1 to 3 read-only exploration sub-tasks.",
                    },
                    "budget_share": {"type": "number", "description": "Fraction of parent task budget (0.05-0.75)."},
                },
                "required": ["tasks"],
            },
            handler=_delegate_task,
            group="advanced",
            read_only=True,
        )
    )
