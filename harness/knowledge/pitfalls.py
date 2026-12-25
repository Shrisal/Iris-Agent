"""Layer 2: The Pitfall & Anti-Pattern Ledger (Negative Memory).

Stores crisp `Context Trigger -> Mistake / Error Signature -> Correct Action` rules
and injects matching warnings automatically before execution.
"""

from __future__ import annotations

import re

from harness.knowledge.store import KnowledgeRecord, KnowledgeStore

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _slug(text: str) -> str:
    return _SLUG_RE.sub("_", text.strip().lower()).strip("_")[:48] or "pitfall"


class PitfallLedger:
    """Negative memory store preventing repeat environment and command mistakes."""

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store

    def record_pitfall(
        self,
        *,
        trigger: str,
        error_signature: str,
        correct_action: str,
        scope: str = "global",
        confidence: float = 0.85,
    ) -> str:
        """Upsert a Pitfall rule deduplicated by normalized trigger + error signature."""
        pitfall_id = f"pitfall:{_slug(scope)}:{_slug(trigger)}:{_slug(error_signature)}"
        title = f"Avoid: {error_signature[:80]}"
        content = f"Trigger: {trigger}\nMistake/Error: {error_signature}\nCorrect Action: {correct_action}"
        self.store.upsert(
            record_id=pitfall_id,
            kind="pitfall",
            scope=scope,
            title=title,
            content=content,
            trigger=f"{trigger} {error_signature}",
            confidence=confidence,
        )
        return pitfall_id

    def match(self, context_text: str, scopes: set[str] | None = None, limit: int = 5) -> list[KnowledgeRecord]:
        """Return Pitfall rules matching the prompt, command, or error context."""
        low = (context_text or "").lower()
        # First check direct substring trigger hits (deterministic, zero miss)
        direct: list[KnowledgeRecord] = []
        seen: set[str] = set()
        for rec in self.store.list_by_kind("pitfall"):
            if scopes and rec.scope not in scopes and rec.scope != "global":
                continue
            trig_words = [w for w in re.findall(r"[a-z0-9_]+", rec.trigger.lower()) if len(w) >= 3]
            if trig_words and sum(1 for w in trig_words if w in low) >= max(1, min(2, len(trig_words))):
                rec.score = 1.0
                direct.append(rec)
                seen.add(rec.record_id)

        hybrid = self.store.search(context_text, kinds={"pitfall"}, scopes=scopes, limit=limit)
        for rec in hybrid:
            if rec.record_id not in seen:
                direct.append(rec)
                seen.add(rec.record_id)
        return direct[:limit]

    def list_pitfalls(self) -> list[KnowledgeRecord]:
        return self.store.list_by_kind("pitfall")
