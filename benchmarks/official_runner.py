"""Deterministic official dataset selector (SWE-bench Verified N=25 & BFCL N=40)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def select_deterministic_subset(
    items: list[dict[str, Any]],
    n: int,
    *,
    id_key: str = "instance_id",
) -> list[dict[str, Any]]:
    """Select the first `n` items sorted alphabetically by `id_key` (zero cherry-picking)."""
    ordered = sorted(items, key=lambda row: str(row.get(id_key) or ""))
    return ordered[: max(0, int(n))]


def load_official_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load an official benchmark JSONL or JSON array file."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if Path(path).suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    return json.loads(raw)


def build_swebench_plan(dataset_path: Path, *, n: int = 25) -> dict[str, Any]:
    """Return a deterministic, auditable SWE-bench Verified N-task comparison spec."""
    items = select_deterministic_subset(load_official_jsonl(dataset_path), n, id_key="instance_id")
    return {
        "benchmark": "princeton-nlp/SWE-bench_Verified",
        "selection_rule": f"alphabetical_first_{n}_by_instance_id",
        "count": len(items),
        "instance_ids": [str(x.get("instance_id")) for x in items],
        "competitors": [
            "iris-agent",
            "NousResearch/hermes-agent (python 3.14, default)",
            "NousResearch/hermes-agent (python 3.14, tuned)",
        ],
    }


def build_bfcl_plan(dataset_path: Path, *, n: int = 40) -> dict[str, Any]:
    """Return a deterministic, auditable BFCL multi-turn N-task scaling spec (10/25/50 MCP tools)."""
    items = select_deterministic_subset(load_official_jsonl(dataset_path), n, id_key="id")
    return {
        "benchmark": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "selection_rule": f"alphabetical_first_{n}_by_id",
        "count": len(items),
        "mcp_tool_counts": [10, 25, 50],
        "ids": [str(x.get("id")) for x in items],
    }
