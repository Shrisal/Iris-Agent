"""Lightweight pre-turn file checkpoints & instant `/undo` rollback."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

_SKIP_DIRS = {
    ".harness_data", ".venv", "__pycache__", ".sandbox_tmp",
    "ENVs", ".git", ".pytest_cache", "node_modules",
}


class TurnCheckpointManager:
    """Snapshots modified/created/deleted files before mutation for byte-exact `/undo`."""

    def __init__(
        self,
        workspace_dir: Path,
        undo_dir: Path,
        max_turns: int = 10,
        max_snapshot_files: int = 80,
        max_snapshot_bytes: int = 1_000_000,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.undo_dir = Path(undo_dir).resolve()
        self.max_turns = max(1, int(max_turns))
        self.max_snapshot_files = max(10, int(max_snapshot_files))
        self.max_snapshot_bytes = max(1024, int(max_snapshot_bytes))
        self._staging: dict[str, dict[str, Any]] | None = None
        self._pre_turn_files: dict[str, bytes] = {}

    def _scan_workspace(self) -> dict[str, bytes]:
        snap: dict[str, bytes] = {}
        if not self.workspace_dir.is_dir():
            return snap
        for dirpath, dirnames, filenames in os.walk(self.workspace_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fname in sorted(filenames):
                if len(snap) >= self.max_snapshot_files:
                    return snap
                fp = Path(dirpath) / fname
                low = fname.lower()
                if low == ".env" or low.startswith(".env."):
                    continue
                try:
                    if fp.stat().st_size > self.max_snapshot_bytes:
                        continue
                    rel = fp.relative_to(self.workspace_dir).as_posix()
                    snap[rel] = fp.read_bytes()
                except OSError:
                    continue
        return snap

    def begin_turn(self) -> None:
        self._staging = {}
        self._pre_turn_files = self._scan_workspace()

    def snapshot_before_write(self, path: Path) -> None:
        if self._staging is None:
            return
        resolved = Path(path).resolve()
        try:
            rel = resolved.relative_to(self.workspace_dir).as_posix()
        except ValueError:
            return
        if rel in self._staging:
            return
        if resolved.is_file():
            self._staging[rel] = {"existed": True, "bytes": resolved.read_bytes()}
        else:
            self._staging[rel] = {"existed": False, "bytes": None}

    def commit_turn(self) -> str | None:
        if self._staging is None:
            return None
        # Workspace diff safety net: also capture files created/modified/deleted via run_command
        post_files = self._scan_workspace()
        all_rels = set(self._pre_turn_files.keys()) | set(post_files.keys())
        for rel in sorted(all_rels):
            if rel in self._staging:
                continue
            pre_b = self._pre_turn_files.get(rel)
            post_b = post_files.get(rel)
            if pre_b is None and post_b is not None:
                self._staging[rel] = {"existed": False, "bytes": None}
            elif pre_b is not None and post_b != pre_b:
                self._staging[rel] = {"existed": True, "bytes": pre_b}

        self._pre_turn_files = {}
        if not self._staging:
            self._staging = None
            return None
        self.undo_dir.mkdir(parents=True, exist_ok=True)
        cp_id = f"cp_{int(time.time() * 1000)}"
        cp_dir = self.undo_dir / cp_id
        # Guarantee unique folder name even if two turns commit in the same ms
        suffix = 0
        while cp_dir.exists():
            suffix += 1
            cp_dir = self.undo_dir / f"{cp_id}_{suffix}"
        cp_dir.mkdir(parents=True, exist_ok=True)

        entries: list[dict[str, Any]] = []
        for idx, (rel, info) in enumerate(sorted(self._staging.items())):
            if info["existed"]:
                blob_name = f"blob_{idx}.bin"
                (cp_dir / blob_name).write_bytes(info["bytes"])
                entries.append({"path": rel, "existed": True, "blob": blob_name})
            else:
                entries.append({"path": rel, "existed": False, "blob": None})

        (cp_dir / "meta.json").write_text(
            json.dumps({"id": cp_dir.name, "entries": entries}, indent=2),
            encoding="utf-8",
        )
        self._staging = None
        self._prune()
        return cp_dir.name

    def _prune(self) -> None:
        if not self.undo_dir.is_dir():
            return
        cps = sorted((p for p in self.undo_dir.iterdir() if p.is_dir() and p.name.startswith("cp_")))
        while len(cps) > self.max_turns:
            oldest = cps.pop(0)
            shutil.rmtree(oldest, ignore_errors=True)

    def undo_last(self) -> list[str]:
        if not self.undo_dir.is_dir():
            return []
        cps = sorted((p for p in self.undo_dir.iterdir() if p.is_dir() and p.name.startswith("cp_")))
        if not cps:
            return []
        latest = cps[-1]
        meta_file = latest / "meta.json"
        if not meta_file.is_file():
            shutil.rmtree(latest, ignore_errors=True)
            return []
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        restored: list[str] = []
        for entry in meta.get("entries", []):
            rel = str(entry["path"])
            target = (self.workspace_dir / rel).resolve()
            try:
                target.relative_to(self.workspace_dir)
            except ValueError:
                continue
            if entry.get("existed"):
                blob_path = latest / str(entry["blob"])
                if blob_path.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(blob_path.read_bytes())
                    restored.append(rel)
            else:
                if target.is_file():
                    target.unlink()
                    restored.append(f"{rel} (deleted)")
        shutil.rmtree(latest, ignore_errors=True)
        return sorted(restored)
