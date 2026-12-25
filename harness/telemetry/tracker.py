"""Telemetry tracking for tokens, caching, latency, and savings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TurnRecord:
    """Telemetry captured for a single LLM request."""

    role: str
    model_id: str
    provider: str
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    latency_ms: float
    used_tool_shim: bool = False
    folded_tokens_saved: int = 0
    step_label: str = ""


@dataclass
class TelemetryTracker:
    """Aggregates per-turn and per-session efficiency metrics."""

    turns: list[TurnRecord] = field(default_factory=list)
    total_folded_tokens_saved: int = 0
    total_steps_executed: int = 0
    total_scratchpads_discarded: int = 0
    total_fast_path_runs: int = 0
    total_planned_runs: int = 0

    def record_turn(self, rec: TurnRecord) -> None:
        self.turns.append(rec)
        self.total_folded_tokens_saved += rec.folded_tokens_saved

    @property
    def total_prompt_tokens(self) -> int:
        return sum(t.prompt_tokens for t in self.turns)

    @property
    def total_completion_tokens(self) -> int:
        return sum(t.completion_tokens for t in self.turns)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def total_cached_tokens(self) -> int:
        return sum(t.cached_tokens for t in self.turns)

    @property
    def total_cost_usd(self) -> float:
        return sum(t.cost_usd for t in self.turns)

    @property
    def avg_latency_ms(self) -> float:
        if not self.turns:
            return 0.0
        return sum(t.latency_ms for t in self.turns) / len(self.turns)

    def summary(self) -> dict[str, Any]:
        return {
            "turns": len(self.turns),
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.total_cached_tokens,
            "folded_tokens_saved": self.total_folded_tokens_saved,
            "cost_usd": round(self.total_cost_usd, 6),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "steps_executed": self.total_steps_executed,
            "scratchpads_discarded": self.total_scratchpads_discarded,
            "fast_path_runs": self.total_fast_path_runs,
            "planned_runs": self.total_planned_runs,
        }

    def format_report(self) -> str:
        s = self.summary()
        return (
            f"Turns: {s['turns']} | Tokens: {s['total_tokens']} "
            f"(in={s['prompt_tokens']}, out={s['completion_tokens']}, cached={s['cached_tokens']})\n"
            f"Folded tokens saved: {s['folded_tokens_saved']} | "
            f"Cost: ${s['cost_usd']:.6f}\n"
            f"Avg latency: {s['avg_latency_ms']} ms | "
            f"Steps: {s['steps_executed']} | Scratchpads discarded: {s['scratchpads_discarded']}\n"
            f"Fast-path runs: {s['fast_path_runs']} | Planned runs: {s['planned_runs']}"
        )
