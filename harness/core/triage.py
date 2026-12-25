"""Complexity triage: Cohesive single-loop default, strict high-bar Planner trigger."""

from __future__ import annotations

import re
from enum import Enum


class ExecutionPath(str, Enum):
    FAST = "fast"
    PLANNED = "planned"


_ENUM_ITEMS_RE = re.compile(r"(?:^|\n)\s*(?:\d+\.|-|\*)\s+", re.MULTILINE)
_MULTI_STAGE_RE = re.compile(
    r"\b(phase\s*\d|stage\s*\d|milestone\s*\d|deliverable|subsystem|architecture migration)\b",
    re.IGNORECASE,
)


def triage_request(user_request: str) -> ExecutionPath:
    """Default to cohesive single-loop Builder (FAST) to eliminate multi-agent tax.

    Only escalate upfront to PLANNED when the request has 3+ explicit enumerated
    deliverables/subsystems or 90+ words with explicit multi-stage structure.
    """
    text = (user_request or "").strip()
    if not text:
        return ExecutionPath.FAST

    enum_count = len(_ENUM_ITEMS_RE.findall(text))
    if enum_count >= 3:
        return ExecutionPath.PLANNED

    words = text.split()
    if len(words) >= 90 and _MULTI_STAGE_RE.search(text):
        return ExecutionPath.PLANNED

    return ExecutionPath.FAST
