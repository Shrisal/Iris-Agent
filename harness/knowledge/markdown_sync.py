"""Bidirectional human-editable Markdown memory mirror (`USER.md`, `MEMORY.md`, `SOUL.md`)."""

from __future__ import annotations

from pathlib import Path

from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.store import KnowledgeStore


class MarkdownMemoryMirror:
    """Keeps plain Markdown files synced bidirectionally with SQLite FTS5 knowledge."""

    def __init__(
        self,
        store: KnowledgeStore,
        cards: BriefingCardManager,
        iris_home: Path,
        workspace_dir: Path,
    ) -> None:
        self.store = store
        self.cards = cards
        self.iris_home = Path(iris_home)
        self.workspace_dir = Path(workspace_dir)
        self.user_md = self.iris_home / "USER.md"
        self.soul_md = self.iris_home / "SOUL.md"
        self.memory_md = self.workspace_dir / ".iris" / "MEMORY.md"
        self._last_mtimes: dict[str, float] = {}

    def export_to_markdown(self) -> dict[str, str]:
        """Export preferences -> `USER.md`, persona -> `SOUL.md`, workspace cards -> `MEMORY.md`."""
        self.iris_home.mkdir(parents=True, exist_ok=True)
        self.memory_md.parent.mkdir(parents=True, exist_ok=True)
        ws_scope = f"workspace:{self.workspace_dir.name}"

        user_lines: list[str] = ["# USER.md — Persistent User Preferences", ""]
        soul_lines: list[str] = ["# SOUL.md — Assistant Persona & Tone", ""]
        mem_lines: list[str] = [f"# MEMORY.md — {self.workspace_dir.name}", ""]

        for c in self.cards.list_cards():
            if c.scope == "global" and c.title == "user_preferences":
                user_lines.append(c.content.strip())
            elif c.scope == "global" and c.title == "soul":
                soul_lines.append(c.content.strip())
            elif c.scope == ws_scope:
                mem_lines.append(f"## {c.title}\n{c.content.strip()}\n")

        self.user_md.write_text("\n".join(user_lines).rstrip() + "\n", encoding="utf-8")
        self.soul_md.write_text("\n".join(soul_lines).rstrip() + "\n", encoding="utf-8")
        self.memory_md.write_text("\n".join(mem_lines).rstrip() + "\n", encoding="utf-8")

        for p in (self.user_md, self.soul_md, self.memory_md):
            self._last_mtimes[str(p)] = p.stat().st_mtime
        return {
            "user_md": str(self.user_md),
            "soul_md": str(self.soul_md),
            "memory_md": str(self.memory_md),
        }

    def sync_from_markdown(self) -> list[str]:
        """Ingest hand-edited `USER.md`, `SOUL.md`, and `MEMORY.md` back into SQLite FTS5."""
        updated: list[str] = []
        ws_scope = f"workspace:{self.workspace_dir.name}"

        if self.user_md.is_file():
            mt = self.user_md.stat().st_mtime
            if mt > self._last_mtimes.get(str(self.user_md), 0.0):
                body = self._strip_h1(self.user_md.read_text(encoding="utf-8", errors="replace"))
                self.cards.upsert_card(scope="global", title="user_preferences", content=body[:2000], confidence=0.95)
                self._last_mtimes[str(self.user_md)] = mt
                updated.append("USER.md")

        if self.soul_md.is_file():
            mt = self.soul_md.stat().st_mtime
            if mt > self._last_mtimes.get(str(self.soul_md), 0.0):
                body = self._strip_h1(self.soul_md.read_text(encoding="utf-8", errors="replace"))
                self.cards.upsert_card(scope="global", title="soul", content=body[:2000], confidence=0.95)
                self._last_mtimes[str(self.soul_md)] = mt
                updated.append("SOUL.md")

        if self.memory_md.is_file():
            mt = self.memory_md.stat().st_mtime
            if mt > self._last_mtimes.get(str(self.memory_md), 0.0):
                body = self._strip_h1(self.memory_md.read_text(encoding="utf-8", errors="replace"))
                self.cards.upsert_card(scope=ws_scope, title="memory_md", content=body[:4000], confidence=0.9)
                self._last_mtimes[str(self.memory_md)] = mt
                updated.append("MEMORY.md")

        return updated

    @staticmethod
    def _strip_h1(text: str) -> str:
        lines = [ln for ln in text.splitlines() if not ln.startswith("# ")]
        return "\n".join(lines).strip()
