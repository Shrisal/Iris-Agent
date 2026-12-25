"""Local raw-output observation cache for on-demand re-expansion."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CachedObservation:
    """Stored raw tool output with lightweight metadata for folding receipts."""

    cache_id: str
    tool_name: str
    raw_content: str
    line_count: int
    char_count: int
    summary: str
    exit_code: int | None = None
    created_at: float = 0.0

    def to_receipt(self) -> str:
        exit_part = f", exit={self.exit_code}" if self.exit_code is not None else ""
        return (
            f"[Folded {self.cache_id} ({self.tool_name}): {self.summary}, "
            f"{self.line_count} lines/{self.char_count} chars{exit_part}; "
            f'call expand_observation("{self.cache_id}") to re-read]'
        )


def _summarize_output(tool_name: str, raw: str) -> str:
    """Extract high-signal anchors (paths, symbols, exit codes, test/error lines)."""
    import re

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return "empty output"

    anchors: list[str] = []
    # Extract exit code / test summary / errors
    for ln in lines:
        low = ln.lower()
        if "[exit=" in low or re.search(r"\b(ok|failed|error|passed|all_targets_ok)\b", low):
            if ln[:70] not in anchors:
                anchors.append(ln[:70])
            if len(anchors) >= 3:
                break

    # Extract file headers or Python symbols
    if len(anchors) < 4:
        for ln in lines:
            if ln.startswith("=== ") or re.match(r"^(?:\d+:\s*)?(?:class|def)\s+\w+", ln):
                anchors.append(ln[:60])
                if len(anchors) >= 4:
                    break

    if not anchors:
        return f"'{lines[0][:60]}' ... '{lines[-1][:45]}'"
    return " | ".join(anchors)


class ObservationCache:
    """In-memory + optional disk-backed cache of full tool observations."""

    def __init__(self, persist_dir: Path | None = None) -> None:
        self._items: dict[str, CachedObservation] = {}
        self._counter = 0
        self._persist_dir = persist_dir

    def store(
        self,
        tool_name: str,
        raw_content: str,
        *,
        summary: str | None = None,
        exit_code: int | None = None,
    ) -> CachedObservation:
        self._counter += 1
        cache_id = f"obs_{self._counter:03d}"
        obs = CachedObservation(
            cache_id=cache_id,
            tool_name=tool_name,
            raw_content=raw_content,
            line_count=len(raw_content.splitlines()) or 1,
            char_count=len(raw_content),
            summary=summary or _summarize_output(tool_name, raw_content),
            exit_code=exit_code,
            created_at=time.time(),
        )
        self._items[cache_id] = obs
        if self._persist_dir is not None:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            out_file = self._persist_dir / f"{cache_id}.json"
            out_file.write_text(
                json.dumps(
                    {
                        "cache_id": obs.cache_id,
                        "tool_name": obs.tool_name,
                        "summary": obs.summary,
                        "exit_code": obs.exit_code,
                        "raw_content": obs.raw_content,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        return obs

    def get(self, cache_id: str) -> CachedObservation | None:
        obs = self._items.get(cache_id)
        if obs is not None:
            return obs
        if self._persist_dir is not None:
            cand = self._persist_dir / f"{cache_id}.json"
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                obs = CachedObservation(
                    cache_id=data["cache_id"],
                    tool_name=data["tool_name"],
                    raw_content=data["raw_content"],
                    line_count=len(data["raw_content"].splitlines()) or 1,
                    char_count=len(data["raw_content"]),
                    summary=data.get("summary", ""),
                    exit_code=data.get("exit_code"),
                )
                self._items[cache_id] = obs
                return obs
        return None

    def list_ids(self) -> list[str]:
        return list(self._items.keys())

    def clear(self) -> None:
        self._items.clear()
