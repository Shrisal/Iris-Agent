"""Layer 1: Scoped Briefing Cards (synced between Markdown files and SQLite)."""

from __future__ import annotations

import re
from pathlib import Path

from harness.context.budget import estimate_tokens
from harness.knowledge.store import KnowledgeRecord, KnowledgeStore

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _slug(text: str) -> str:
    return _SLUG_RE.sub("_", text.strip().lower()).strip("_") or "card"


class BriefingCardManager:
    """Manages human-editable Markdown Briefing Cards synchronized with SQLite."""

    def __init__(self, store: KnowledgeStore, cards_dir: Path) -> None:
        self.store = store
        self.cards_dir = Path(cards_dir)
        self.cards_dir.mkdir(parents=True, exist_ok=True)

    def upsert_card(
        self,
        *,
        scope: str,
        title: str,
        content: str,
        confidence: float = 0.85,
    ) -> str:
        """Create or update a Briefing Card in both SQLite and Markdown."""
        card_id = f"card:{_slug(scope)}:{_slug(title)}"
        self.store.upsert(
            record_id=card_id,
            kind="card",
            scope=scope,
            title=title,
            content=content.strip(),
            confidence=confidence,
        )
        md_path = self.cards_dir / f"{_slug(scope)}__{_slug(title)}.md"
        md_body = (
            f"---\n"
            f"id: {card_id}\n"
            f"scope: {scope}\n"
            f"title: {title}\n"
            f"confidence: {confidence:.2f}\n"
            f"---\n\n"
            f"{content.strip()}\n"
        )
        md_path.write_text(md_body, encoding="utf-8")
        return card_id

    def sync_from_disk(self) -> int:
        """Load any user-edited Markdown cards from cards_dir into SQLite."""
        count = 0
        for md_path in sorted(self.cards_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8", errors="replace")
            meta: dict[str, str] = {}
            body = text
            if text.startswith("---"):
                parts = text.split("---", 2)
                if len(parts) == 3:
                    for line in parts[1].splitlines():
                        if ":" in line:
                            k, v = line.split(":", 1)
                            meta[k.strip()] = v.strip()
                    body = parts[2].strip()
            scope = meta.get("scope", "global")
            title = meta.get("title", md_path.stem)
            card_id = meta.get("id", f"card:{_slug(scope)}:{_slug(title)}")
            conf = float(meta.get("confidence", "0.85") or 0.85)
            self.store.upsert(
                record_id=card_id,
                kind="card",
                scope=scope,
                title=title,
                content=body,
                confidence=conf,
            )
            count += 1
        return count

    def list_cards(self) -> list[KnowledgeRecord]:
        return self.store.list_by_kind("card")

    def retrieve_budgeted(
        self,
        query: str,
        scopes: set[str],
        max_tokens: int = 800,
    ) -> list[KnowledgeRecord]:
        hits = self.store.search(query, kinds={"card"}, scopes=scopes, limit=10)
        selected: list[KnowledgeRecord] = []
        used = 0
        for rec in hits:
            cost = estimate_tokens(f"### {rec.title} ({rec.scope})\n{rec.content}")
            if used + cost > max_tokens and selected:
                break
            selected.append(rec)
            used += cost
        return selected
