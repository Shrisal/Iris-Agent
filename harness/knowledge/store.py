"""Embedded SQLite + FTS5 + local vector hybrid search store."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor
from harness.knowledge.embeddings import LocalEmbedder, cosine_similarity

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@dataclass
class KnowledgeRecord:
    """Unified record stored in SQLite for cards, pitfalls, and skill indexes."""

    record_id: str
    kind: str  # "card" | "pitfall" | "skill"
    scope: str  # e.g. "global", "os:windows", "workspace:AI Harness v1", "topic:openrouter"
    title: str
    content: str
    trigger: str = ""
    confidence: float = 0.8
    hits: int = 0
    updated_at: float = 0.0
    score: float = 0.0


class KnowledgeStore:
    """SQLite + FTS5 + cosine hybrid search engine for local harness memory."""

    def __init__(
        self,
        db_path: Path,
        embedder: LocalEmbedder | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or LocalEmbedder()
        self.redactor = redactor or DEFAULT_REDACTOR
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS records (
                    record_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    trigger TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.8,
                    hits INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    embedding TEXT NOT NULL DEFAULT '[]'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
                    record_id UNINDEXED,
                    title,
                    content,
                    trigger,
                    scope
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert(
        self,
        *,
        record_id: str,
        kind: str,
        scope: str,
        title: str,
        content: str,
        trigger: str = "",
        confidence: float = 0.8,
    ) -> None:
        """Insert or update a knowledge record (scrubbing secrets before persisting)."""
        safe_title = self.redactor.redact_text(title)
        safe_content = self.redactor.redact_text(content)
        safe_trigger = self.redactor.redact_text(trigger)
        now = time.time()
        vec = self.embedder.embed(f"{safe_title} {safe_trigger} {safe_content} {scope}")

        with self._lock:
            existing = self._conn.execute(
                "SELECT hits FROM records WHERE record_id = ?", (record_id,)
            ).fetchone()
            hits = int(existing["hits"]) if existing else 0

            self._conn.execute(
                """
                INSERT OR REPLACE INTO records
                    (record_id, kind, scope, title, content, trigger, confidence, hits, updated_at, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    kind,
                    scope,
                    safe_title,
                    safe_content,
                    safe_trigger,
                    max(0.0, min(1.0, confidence)),
                    hits,
                    now,
                    json.dumps(vec),
                ),
            )
            self._conn.execute("DELETE FROM records_fts WHERE record_id = ?", (record_id,))
            self._conn.execute(
                "INSERT INTO records_fts (record_id, title, content, trigger, scope) VALUES (?, ?, ?, ?, ?)",
                (record_id, safe_title, safe_content, safe_trigger, scope),
            )
            self._conn.commit()

    def delete(self, record_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM records WHERE record_id = ?", (record_id,))
            self._conn.execute("DELETE FROM records_fts WHERE record_id = ?", (record_id,))
            self._conn.commit()

    def list_by_kind(self, kind: str | None = None) -> list[KnowledgeRecord]:
        with self._lock:
            if kind:
                rows = self._conn.execute(
                    "SELECT * FROM records WHERE kind = ? ORDER BY confidence DESC, updated_at DESC",
                    (kind,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM records ORDER BY kind, confidence DESC, updated_at DESC"
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def search(
        self,
        query: str,
        *,
        kinds: set[str] | None = None,
        scopes: set[str] | None = None,
        limit: int = 8,
    ) -> list[KnowledgeRecord]:
        """Hybrid FTS5 + local dense-vector cosine similarity search."""
        q_vec = self.embedder.embed(query)
        fts_scores: dict[str, float] = {}

        tokens = [t for t in _FTS_TOKEN_RE.findall(query or "") if len(t) >= 2][:12]
        with self._lock:
            if tokens:
                fts_query = " OR ".join(f'"{t}"' for t in tokens)
                try:
                    rows = self._conn.execute(
                        "SELECT record_id, bm25(records_fts) AS rank FROM records_fts WHERE records_fts MATCH ? LIMIT 40",
                        (fts_query,),
                    ).fetchall()
                    for row in rows:
                        # bm25 returns negative values (more negative = better)
                        fts_scores[row["record_id"]] = 1.0 / (1.0 + abs(float(row["rank"])))
                except sqlite3.OperationalError:
                    pass

            all_rows = self._conn.execute("SELECT * FROM records").fetchall()
            scored: list[KnowledgeRecord] = []
            for row in all_rows:
                if kinds and row["kind"] not in kinds:
                    continue
                if scopes and row["scope"] not in scopes and row["scope"] != "global":
                    continue
                vec = json.loads(row["embedding"]) if row["embedding"] else []
                sem_sim = max(0.0, cosine_similarity(q_vec, vec))
                kw_sim = fts_scores.get(row["record_id"], 0.0)
                conf = float(row["confidence"])
                combined = (0.55 * kw_sim + 0.45 * sem_sim) * (0.5 + 0.5 * conf)
                # Also allow exact scope matches a small boost
                if scopes and row["scope"] in scopes:
                    combined += 0.08
                rec = self._row_to_record(row, score=combined)
                if combined > 0.05 or kw_sim > 0:
                    scored.append(rec)

            scored.sort(key=lambda r: r.score, reverse=True)
            top = scored[:limit]
            for rec in top:
                self._conn.execute(
                    "UPDATE records SET hits = hits + 1 WHERE record_id = ?", (rec.record_id,)
                )
            if top:
                self._conn.commit()
            return top

    def decay_and_prune(self, *, decay_factor: float = 0.95, min_confidence: float = 0.15) -> int:
        """Down-rank unused older records and prune those below min_confidence."""
        cutoff = time.time() - 86_400 * 7
        with self._lock:
            self._conn.execute(
                "UPDATE records SET confidence = confidence * ? WHERE updated_at < ? AND hits = 0",
                (decay_factor, cutoff),
            )
            stale = self._conn.execute(
                "SELECT record_id FROM records WHERE confidence < ?", (min_confidence,)
            ).fetchall()
            pruned = 0
            for row in stale:
                self.delete(row["record_id"])
                pruned += 1
            self._conn.commit()
            return pruned

    @staticmethod
    def _row_to_record(row: sqlite3.Row, score: float = 0.0) -> KnowledgeRecord:
        return KnowledgeRecord(
            record_id=row["record_id"],
            kind=row["kind"],
            scope=row["scope"],
            title=row["title"],
            content=row["content"],
            trigger=row["trigger"],
            confidence=float(row["confidence"]),
            hits=int(row["hits"]),
            updated_at=float(row["updated_at"]),
            score=score,
        )
