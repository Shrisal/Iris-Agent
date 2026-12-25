"""SQLite FTS5 lazy plugin registry with immutable SHA-256 lockfile (`iris-lock.json`)."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Any

from harness.plugins.builtin_catalog import BUILTIN_PLUGINS
from harness.plugins.manifest import PluginManifest, compute_dir_sha256, load_plugin_manifest

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class PluginManager:
    """Manages commit-pinned plugins & `agentskills.io` skills at 0 Turn-1 token cost."""

    def __init__(self, iris_home: Path, db_path: Path | None = None) -> None:
        self.iris_home = Path(iris_home)
        self.plugins_dir = self.iris_home / "plugins"
        self.skills_dir = self.iris_home / "skills"
        self.lock_path = self.iris_home / "iris-lock.json"
        self.db_path = Path(db_path) if db_path else (self.iris_home / "plugins.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()
        self.index_builtins()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS plugins (
                    name TEXT PRIMARY KEY,
                    category TEXT NOT NULL DEFAULT 'developer',
                    description TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'builtin',
                    commit_sha TEXT NOT NULL DEFAULT '',
                    sha256 TEXT NOT NULL DEFAULT '',
                    permissions_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS plugins_fts USING fts5(
                    name,
                    category,
                    description,
                    tokenize = 'porter unicode61'
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def index_plugin(self, *, name: str, category: str, description: str, source: str = "builtin", commit_sha: str = "", sha256: str = "", permissions: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM plugins_fts WHERE name = ?", (name,))
            self._conn.execute(
                """
                INSERT OR REPLACE INTO plugins
                    (name, category, description, source, commit_sha, sha256, permissions_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (name, category, description, source, commit_sha, sha256, json.dumps(permissions or {})),
            )
            self._conn.execute(
                "INSERT INTO plugins_fts (name, category, description) VALUES (?, ?, ?)",
                (name, category, description),
            )
            self._conn.commit()

    def index_builtins(self) -> int:
        for p in BUILTIN_PLUGINS:
            self.index_plugin(
                name=p["name"],
                category=p["category"],
                description=p["description"],
                source="builtin",
                permissions={
                    "env_allowlist": p.get("env_allowlist", []),
                    "allowed_domains": p.get("allowed_domains", []),
                },
            )
        return len(BUILTIN_PLUGINS)

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(query or "") if len(t) >= 2]
        if not tokens:
            return self.list_plugins()[:limit]
        fts_q = " OR ".join(f'"{t}"*' for t in tokens[:10])
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.name, p.category, p.description, p.source, p.commit_sha, p.sha256
                FROM plugins_fts
                JOIN plugins p ON p.name = plugins_fts.name
                WHERE plugins_fts MATCH ?
                ORDER BY bm25(plugins_fts)
                LIMIT ?
                """,
                (fts_q, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_plugins(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT name, category, description, source, commit_sha, sha256 FROM plugins ORDER BY name"
            ).fetchall()
        return [dict(r) for r in rows]

    def load_lockfile(self) -> dict[str, Any]:
        if not self.lock_path.is_file():
            return {"plugins": {}}
        try:
            data = json.loads(self.lock_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {"plugins": {}}
        except (OSError, json.JSONDecodeError):
            return {"plugins": {}}

    def _save_lockfile(self, data: dict[str, Any]) -> None:
        self.iris_home.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.iris_home), prefix=".lock_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
            os.replace(tmp_name, self.lock_path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass

    def install_local_plugin(self, source_dir: Path | str, *, commit_sha: str = "") -> PluginManifest:
        """Install a plugin from a directory containing `iris-plugin.toml` and pin its SHA-256."""
        src = Path(source_dir).expanduser().resolve()
        manifest = load_plugin_manifest(src)
        if commit_sha:
            manifest.commit_sha = commit_sha
        dest = self.plugins_dir / manifest.name
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dest)
        digest = compute_dir_sha256(dest)
        manifest.sha256 = digest

        lock = self.load_lockfile()
        lock.setdefault("plugins", {})[manifest.name] = {
            "version": manifest.version,
            "commit_sha": manifest.commit_sha,
            "sha256": digest,
            "path": str(dest),
            "env_allowlist": manifest.env_allowlist,
            "allowed_domains": manifest.allowed_domains,
        }
        self._save_lockfile(lock)
        self.index_plugin(
            name=manifest.name,
            category=manifest.category,
            description=manifest.description,
            source="installed",
            commit_sha=manifest.commit_sha,
            sha256=digest,
            permissions={
                "env_allowlist": manifest.env_allowlist,
                "allowed_domains": manifest.allowed_domains,
                "fs_scope": manifest.fs_scope,
            },
        )
        return manifest

    def remove_plugin(self, name: str) -> bool:
        lock = self.load_lockfile()
        plugins_map = lock.get("plugins") or {}
        if name not in plugins_map:
            return False
        dest = self.plugins_dir / name
        if dest.is_dir():
            shutil.rmtree(dest)
        del plugins_map[name]
        self._save_lockfile(lock)
        with self._lock:
            self._conn.execute("DELETE FROM plugins WHERE name = ? AND source = 'installed'", (name,))
            self._conn.execute("DELETE FROM plugins_fts WHERE name = ?", (name,))
            self._conn.commit()
        return True

    def verify_lockfile(self) -> dict[str, Any]:
        """Verify SHA-256 integrity of every installed plugin in `iris-lock.json`."""
        lock = self.load_lockfile()
        entries = lock.get("plugins") or {}
        verified: list[str] = []
        tampered: list[dict[str, str]] = []
        for name, info in entries.items():
            p = Path(str(info.get("path") or (self.plugins_dir / name)))
            if not p.is_dir():
                tampered.append({"name": name, "reason": "missing_directory"})
                continue
            actual = compute_dir_sha256(p)
            expected = str(info.get("sha256") or "")
            if actual != expected:
                tampered.append({"name": name, "reason": "sha256_mismatch"})
            else:
                verified.append(name)
        return {"ok": len(tampered) == 0, "verified": verified, "tampered": tampered}

    def install_agentskill(self, source: Path | str, *, name: str = "", commit_sha: str = "") -> dict[str, Any]:
        """Install an `agentskills.io` / Hermes-compatible `SKILL.md` file or folder with SHA-256 pinning."""
        src = Path(source).expanduser().resolve()
        if src.is_file():
            skill_name = name or src.parent.name or "skill"
            dest = self.skills_dir / skill_name
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / "SKILL.md")
        elif src.is_dir():
            skill_name = name or src.name
            dest = self.skills_dir / skill_name
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dest)
        else:
            raise FileNotFoundError(f"Skill source not found: {src}")
        digest = compute_dir_sha256(dest)
        lock = self.load_lockfile()
        lock.setdefault("skills", {})[skill_name] = {
            "commit_sha": commit_sha,
            "sha256": digest,
            "path": str(dest),
        }
        self._save_lockfile(lock)
        return {"name": skill_name, "path": str(dest), "sha256": digest, "commit_sha": commit_sha}
