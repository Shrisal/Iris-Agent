"""SQLite + FTS5 local index for zero-bloat lazy MCP tool virtualization."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class MCPToolIndex:
    """Indexes MCP tool metadata in SQLite FTS5 for <5ms search and 0 Turn-1 schema bloat."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS mcp_tools (
                    server_name TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    input_schema TEXT NOT NULL DEFAULT '{}',
                    read_only INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL DEFAULT 0,
                    PRIMARY KEY (server_name, tool_name)
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS mcp_tools_fts USING fts5(
                    server_name,
                    tool_name,
                    description,
                    tokenize = 'porter unicode61'
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_server_tools(self, server_name: str, tools: list[dict[str, Any]]) -> int:
        """Replace cached tools for ``server_name`` and rebuild its FTS5 entries."""
        now = time.time()
        with self._lock:
            self._conn.execute("DELETE FROM mcp_tools WHERE server_name = ?", (server_name,))
            self._conn.execute("DELETE FROM mcp_tools_fts WHERE server_name = ?", (server_name,))
            count = 0
            for t in tools:
                tname = str(t.get("name") or "").strip()
                if not tname:
                    continue
                desc = str(t.get("description") or "").strip()
                schema = t.get("inputSchema") or t.get("parameters") or {"type": "object", "properties": {}}
                ann = t.get("annotations") if isinstance(t.get("annotations"), dict) else {}
                read_only = 1 if ann.get("readOnlyHint") else 0
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO mcp_tools
                        (server_name, tool_name, description, input_schema, read_only, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (server_name, tname, desc, json.dumps(schema), read_only, now),
                )
                self._conn.execute(
                    "INSERT INTO mcp_tools_fts (server_name, tool_name, description) VALUES (?, ?, ?)",
                    (server_name, tname, desc),
                )
                count += 1
            self._conn.commit()
            return count

    def remove_server(self, server_name: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM mcp_tools WHERE server_name = ?", (server_name,))
            self._conn.execute("DELETE FROM mcp_tools_fts WHERE server_name = ?", (server_name,))
            self._conn.commit()

    def list_server_tools(self, server_name: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if server_name:
                rows = self._conn.execute(
                    "SELECT server_name, tool_name, description, input_schema, read_only FROM mcp_tools WHERE server_name = ? ORDER BY tool_name",
                    (server_name,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT server_name, tool_name, description, input_schema, read_only FROM mcp_tools ORDER BY server_name, tool_name"
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                schema = json.loads(r["input_schema"])
            except json.JSONDecodeError:
                schema = {"type": "object", "properties": {}}
            out.append(
                {
                    "server_name": str(r["server_name"]),
                    "name": str(r["tool_name"]),
                    "description": str(r["description"]),
                    "inputSchema": schema,
                    "read_only": bool(r["read_only"]),
                }
            )
        return out

    def search(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Run fast FTS5 search over indexed MCP tools."""
        tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(query or "") if len(t) >= 2]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{tok}"*' for tok in tokens[:10])
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.server_name, m.tool_name, m.description, m.read_only, bm25(mcp_tools_fts) AS rank
                FROM mcp_tools_fts
                JOIN mcp_tools m
                  ON m.server_name = mcp_tools_fts.server_name
                 AND m.tool_name = mcp_tools_fts.tool_name
                WHERE mcp_tools_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [
            {
                "server_name": str(r["server_name"]),
                "tool_name": str(r["tool_name"]),
                "description": str(r["description"]),
                "read_only": bool(r["read_only"]),
                "rank": float(r["rank"]),
            }
            for r in rows
        ]

    def server_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT server_name, COUNT(*) AS cnt FROM mcp_tools GROUP BY server_name ORDER BY server_name"
            ).fetchall()
        return {str(r["server_name"]): int(r["cnt"]) for r in rows}

    def format_briefing_index(self) -> str:
        """Return a 1-line ultra-compact MCP server summary (~12 tokens/server)."""
        counts = self.server_counts()
        if not counts:
            return ""
        parts = [f"{name} ({cnt} tool{'s' if cnt != 1 else ''})" for name, cnt in counts.items()]
        return "[MCP Servers: " + ", ".join(parts) + "]"
