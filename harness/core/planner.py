"""Ultra-lean Planner (no tool schema bloat, tiny context)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from harness.config.settings import HarnessConfig
from harness.core.profiles import ProfileName, get_profile
from harness.router.models import ChatMessage, Role
from harness.router.router import AdaptiveModelRouter
from harness.telemetry.tracker import TelemetryTracker, TurnRecord

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class PlanStep:
    """Single scoped step assigned to a sequential Specialist Profile."""

    index: int
    objective: str
    acceptance_criteria: str
    profile: ProfileName = ProfileName.BUILDER
    pointers: list[str] = field(default_factory=list)


class Planner:
    """Generates a concise ordered step plan without receiving raw tool schemas."""

    def __init__(
        self,
        config: HarnessConfig,
        router: AdaptiveModelRouter,
        telemetry: TelemetryTracker | None = None,
    ) -> None:
        self.config = config
        self.router = router
        self.telemetry = telemetry

    async def create_plan(
        self,
        user_request: str,
        knowledge_briefing: str = "",
        completed_receipts: list[str] | None = None,
    ) -> list[PlanStep]:
        """Ask the Planner role for 1..max_plan_steps crisp steps."""
        max_steps = max(1, min(self.config.max_plan_steps, 3))
        system = (
            "You are a concise task planner. Produce ONLY a JSON array of coarse phases (no prose outside JSON).\n"
            f"Use at most {max_steps} coarse phases.\n"
            "Each step object must have:\n"
            '- "objective": short imperative goal\n'
            '- "acceptance_criteria": how to verify completion\n'
            '- "profile": one of "explorer", "builder", "verifier"\n'
            '- "pointers": array of relevant file paths or knowledge tags (can be empty)'
        )
        parts = [f"Request:\n{user_request}"]
        if knowledge_briefing:
            parts.append(f"Relevant Local Knowledge:\n{knowledge_briefing}")
        if completed_receipts:
            parts.append("Completed Step Receipts:\n" + "\n".join(completed_receipts))

        messages = [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content="\n\n".join(parts)),
        ]

        # Planner intentionally receives NO executor tool schemas (keeps context under ~3,000 tokens).
        # Tool-only endpoints (e.g. scaledown/toolcall:free) require a non-empty `tools` array.
        pinned = (getattr(getattr(self.router, "config", None), "preferred_model_id", None) or "").lower()
        planner_tools = None
        if "toolcall" in pinned:
            planner_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "submit_plan",
                        "description": "Submit the concise ordered step plan.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "steps": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "objective": {"type": "string"},
                                            "acceptance_criteria": {"type": "string"},
                                            "profile": {"type": "string", "enum": ["explorer", "builder", "verifier"]},
                                            "pointers": {"type": "array", "items": {"type": "string"}},
                                        },
                                        "required": ["objective", "acceptance_criteria", "profile"],
                                    },
                                }
                            },
                            "required": ["steps"],
                        },
                    },
                }
            ]

        resp = await self.router.chat(
            role=Role.PLANNER,
            messages=messages,
            tools=planner_tools,
            max_tokens=self.config.budgets.planner_max_output_tokens,
            temperature=0.1,
        )
        if self.telemetry is not None:
            self.telemetry.record_turn(
                TurnRecord(
                    role=Role.PLANNER.value,
                    model_id=resp.model_id,
                    provider=resp.provider,
                    cost_usd=resp.cost_usd,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    cached_tokens=resp.cached_tokens,
                    latency_ms=resp.latency_ms,
                    step_label="planner",
                )
            )
        raw_plan = resp.content
        for tc in resp.tool_calls:
            if tc.name == "submit_plan" and isinstance(tc.arguments.get("steps"), list):
                raw_plan = json.dumps(tc.arguments["steps"])
                break
        return self.parse_plan(raw_plan, fallback_request=user_request)

    def parse_plan(self, raw_text: str, fallback_request: str = "") -> list[PlanStep]:
        """Parse JSON plan robustly, falling back to a single Builder step if malformed."""
        data = None
        m = _JSON_BLOCK_RE.search(raw_text or "")
        candidates = [m.group(1)] if m else []
        candidates.append((raw_text or "").strip())
        # Also try slicing between first '[' and last ']'
        lb = (raw_text or "").find("[")
        rb = (raw_text or "").rfind("]")
        if lb != -1 and rb > lb:
            candidates.append(raw_text[lb : rb + 1])

        for cand in candidates:
            try:
                parsed = json.loads(cand)
                if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
                    data = parsed["steps"]
                    break
                if isinstance(parsed, list):
                    data = parsed
                    break
            except json.JSONDecodeError:
                continue

        if not data:
            return [
                PlanStep(
                    index=1,
                    objective=fallback_request or "Complete user request",
                    acceptance_criteria="Request answered and verified.",
                    profile=ProfileName.BUILDER,
                )
            ]

        steps: list[PlanStep] = []
        cap = max(1, min(self.config.max_plan_steps, 3))
        for idx, item in enumerate(data[:cap], start=1):
            if not isinstance(item, dict):
                continue
            prof = get_profile(item.get("profile", "builder")).name
            steps.append(
                PlanStep(
                    index=idx,
                    objective=str(item.get("objective") or f"Step {idx}").strip(),
                    acceptance_criteria=str(item.get("acceptance_criteria") or "Completed cleanly.").strip(),
                    profile=prof,
                    pointers=[str(p) for p in (item.get("pointers") or []) if p],
                )
            )
        return steps or [
            PlanStep(
                index=1,
                objective=fallback_request or "Complete user request",
                acceptance_criteria="Request answered and verified.",
                profile=ProfileName.BUILDER,
            )
        ]
