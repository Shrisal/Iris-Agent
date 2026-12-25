"""Rolling multi-turn conversational memory (`SessionThread`).

Maintains continuity across interactive turns WITHOUT dragging raw tool dumps:
  - Last `max_pairs` (default 6) compact User/Assistant message pairs (<= 900 tokens).
  - Compact `[Recent Session State]` ledger (<= 150 tokens) tracking files read/edited
    in the last 3 turns and the most recent verification command status.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from harness.context.budget import estimate_tokens


def _trim_chars(text: str, limit: int) -> str:
    clean = (text or "").strip().replace("\r\n", "\n")
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 3)].rstrip() + "..."


@dataclass
class _TurnRecord:
    user: str
    assistant: str
    files_touched: list[str] = field(default_factory=list)
    last_cmd_status: str = ""


class SessionThread:
    """Bounded rolling multi-turn dialogue state decoupled from raw tool observations."""

    def __init__(
        self,
        max_pairs: int = 6,
        max_history_tokens: int = 650,
        max_state_tokens: int = 150,
    ) -> None:
        self.max_pairs = max(1, int(max_pairs))
        self.max_history_tokens = max(100, int(max_history_tokens))
        self.max_state_tokens = max(40, int(max_state_tokens))
        self._turns: list[_TurnRecord] = []
        self._notes: list[str] = []

    def record_turn(
        self,
        user_msg: str,
        assistant_msg: str,
        receipts: list[Any] | None = None,
    ) -> None:
        touched: list[str] = []
        last_cmd = ""
        for rc in receipts or []:
            for ev in getattr(rc, "tool_events", []) or []:
                tname = getattr(ev, "tool_name", "")
                args = getattr(ev, "arguments", {}) or {}
                if tname in ("edit_file", "write_file") and args.get("path"):
                    p = str(args["path"])
                    tag = f"{p} (edited)"
                    if tag not in touched:
                        touched.append(tag)
                elif tname == "read_files":
                    for p in args.get("paths") or []:
                        tag = f"{p} (read)"
                        if tag not in touched and f"{p} (edited)" not in touched:
                            touched.append(tag)
                elif tname == "run_command":
                    cmds = args.get("commands") or []
                    cmd_s = str(cmds[0])[:60] if cmds else "cmd"
                    status = "FAIL" if getattr(ev, "failed", False) else "OK"
                    last_cmd = f"`{cmd_s}` [{status}]"

        self._turns.append(
            _TurnRecord(
                user=_trim_chars(user_msg, 360),
                assistant=_trim_chars(assistant_msg, 320),
                files_touched=touched[:8],
                last_cmd_status=last_cmd,
            )
        )
        if len(self._turns) > self.max_pairs:
            self._turns = self._turns[-self.max_pairs :]

    def add_system_note(self, note: str) -> None:
        cleaned = _trim_chars(note, 200)
        if cleaned:
            self._notes.append(cleaned)
            if len(self._notes) > 4:
                self._notes = self._notes[-4:]

    def clear(self) -> None:
        self._turns.clear()
        self._notes.clear()

    def __len__(self) -> int:
        return len(self._turns)

    def render(self) -> str:
        if not self._turns and not self._notes:
            return ""

        sections: list[str] = []

        # 1. Rolling User/Assistant pairs capped at <= max_history_tokens
        if self._turns or self._notes:
            pair_lines: list[str] = []
            used = 0
            # Include most recent turns first so budget trimming drops oldest first
            kept_blocks: list[str] = []
            for idx, tr in enumerate(reversed(self._turns)):
                block = f"User: {tr.user}\nAssistant: {tr.assistant}"
                cost = estimate_tokens(block)
                if kept_blocks and used + cost > self.max_history_tokens:
                    break
                if not kept_blocks and cost > self.max_history_tokens:
                    char_cap = max(80, self.max_history_tokens * 3)
                    block = _trim_chars(block, char_cap)
                    cost = estimate_tokens(block)
                kept_blocks.append(block)
                used += cost
            kept_blocks.reverse()
            pair_lines.extend(kept_blocks)
            for n in self._notes[-2:]:
                note_ln = f"System: {n}"
                if used + estimate_tokens(note_ln) <= self.max_history_tokens:
                    pair_lines.append(note_ln)
                    used += estimate_tokens(note_ln)
            if pair_lines:
                sections.append("[Recent Conversation]\n" + "\n".join(pair_lines))

        # 2. Compact 3-turn [Recent Session State] ledger (<= max_state_tokens)
        recent = self._turns[-3:]
        files_seen: list[str] = []
        last_cmd = ""
        for tr in recent:
            for f in tr.files_touched:
                if f not in files_seen:
                    files_seen.append(f)
            if tr.last_cmd_status:
                last_cmd = tr.last_cmd_status
        state_lines: list[str] = []
        if files_seen:
            state_lines.append("Files: " + ", ".join(files_seen[:8]))
        if last_cmd:
            state_lines.append("Last verify: " + last_cmd)
        if state_lines:
            state_text = "[Recent Session State]\n" + "\n".join(state_lines)
            if estimate_tokens(state_text) > self.max_state_tokens:
                state_text = _trim_chars(state_text, self.max_state_tokens * 4)
            sections.append(state_text)

        return "\n\n".join(sections)
