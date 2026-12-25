"""Token estimation and per-role/step context budget accounting."""

from __future__ import annotations

from harness.router.models import ChatMessage


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(messages: list[ChatMessage]) -> int:
    """Estimate total prompt tokens across a list of ChatMessages."""
    total = 0
    for m in messages:
        total += 4 + estimate_tokens(m.content)
        if m.tool_calls:
            total += estimate_tokens(str(m.tool_calls))
    return total


class TokenBudgetAccountant:
    """Tracks token budgets and flags overflow risk."""

    def __init__(self, max_context_tokens: int = 12_000) -> None:
        self.max_context_tokens = max_context_tokens
        self.peak_tokens: int = 0
        self.snapshots: list[dict[str, int | str]] = []

    def record(self, label: str, messages: list[ChatMessage]) -> int:
        est = estimate_messages_tokens(messages)
        if est > self.peak_tokens:
            self.peak_tokens = est
        self.snapshots.append({"label": label, "est_tokens": est, "messages": len(messages)})
        return est

    def is_within_budget(self, messages: list[ChatMessage]) -> bool:
        return estimate_messages_tokens(messages) <= self.max_context_tokens

    def summary(self) -> dict[str, int]:
        return {
            "max_context_tokens": self.max_context_tokens,
            "peak_tokens": self.peak_tokens,
            "snapshot_count": len(self.snapshots),
        }
