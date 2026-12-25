"""Asymmetric Observation Folding.

- Active/recent turns (< `fold_after_turns` old) always keep 100% raw tool output.
- Aged bulky tool outputs (>= `fold_after_turns` old and >= `fold_min_chars`) are
  replaced with compact Observation Receipts referencing an ObservationCache ID.
- On-demand expansion via `expand_observation(cache_id)` restores full detail.
"""

from __future__ import annotations

import re

from harness.context.budget import estimate_messages_tokens, estimate_tokens
from harness.context.cache import ObservationCache
from harness.router.models import ChatMessage

_CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".java",
    ".c", ".cpp", ".h", ".toml", ".yaml", ".yml", ".cfg", ".ini",
}
_NOISE_EXTS = {".log", ".txt", ".err", ".out"}
_HEADER_PATH_RE = re.compile(r"^===\s+([^\s(]+)", re.MULTILINE)
_READ_SECTION_SPLIT_RE = re.compile(r"(?=^===\s+[^\n]+?\s+===$)", re.MULTILINE)


def _is_failed_tool_output(text: str) -> bool:
    if text.startswith(("Error:", "Error (", "Error invoking tool", "Error executing", "Atomic rollback", "Blocked:", "Blocked (")):
        return True
    low = text.lower()
    if "[exit=" in low and "[exit=0]" not in low:
        return True
    return False


def _is_active_source_code_read(msg: ChatMessage) -> bool:
    """Return True for `read_files` source/data slices (<16k chars) that should stay hot."""
    if msg.name != "read_files" or len(msg.content) >= 16_000:
        return False
    headers = _HEADER_PATH_RE.findall(msg.content)
    if not headers:
        return False
    has_code = False
    only_noise = True
    for h in headers:
        dot = h.rfind(".")
        ext = h[dot:].lower() if dot != -1 else ""
        if ext in _CODE_EXTS:
            has_code = True
            only_noise = False
        elif ext not in _NOISE_EXTS:
            only_noise = False
    return has_code and not only_noise


class ObservationFolder:
    """Tool-aware cache-preserving threshold folding."""

    def __init__(
        self,
        cache: ObservationCache,
        fold_after_turns: int = 2,
        fold_min_chars: int = 600,
        fold_threshold_tokens: int = 0,
        code_fold_after_turns: int = 6,
        code_pressure_tokens: int = 12_000,
    ) -> None:
        self.cache = cache
        self.fold_after_turns = max(1, fold_after_turns)
        self.fold_min_chars = max(100, fold_min_chars)
        self.fold_threshold_tokens = max(0, fold_threshold_tokens)
        self.code_fold_after_turns = max(self.fold_after_turns, code_fold_after_turns)
        self.code_pressure_tokens = max(0, code_pressure_tokens)
        self.total_chars_saved: int = 0
        self.total_folds: int = 0

    def fold_messages(self, messages: list[ChatMessage]) -> tuple[list[ChatMessage], int]:
        """Return `(folded_messages, tokens_saved_this_pass)`.

        When `fold_threshold_tokens > 0`, leaves message history 100% untouched
        until total estimated prompt tokens exceed the threshold (preserving KV
        prefix caching on short tasks). Active source-code `read_files` slices
        (<4,000 chars) stay unfolded for `code_fold_after_turns` turns unless
        context reaches `code_pressure_tokens`.
        """
        est: int | None = None
        if self.fold_threshold_tokens > 0:
            est = estimate_messages_tokens(messages)
            if est < self.fold_threshold_tokens:
                return messages, 0

        # Identify indices of tool observation messages (role == "tool")
        assistant_indices = [i for i, m in enumerate(messages) if m.role == "assistant"]
        num_turns = len(assistant_indices)
        last_success_tool_idx = max(
            (
                j
                for j, m in enumerate(messages)
                if m.role == "tool"
                and not m.content.startswith(("[Folded obs_", "Skipped run_command"))
                and not _is_failed_tool_output(m.content)
            ),
            default=-1,
        )

        tokens_saved = 0
        folded: list[ChatMessage] = []
        for idx, msg in enumerate(messages):
            if msg.role != "tool" or msg.content.startswith("[Folded obs_"):
                folded.append(msg)
                continue

            # Determine how many assistant turns occurred *after* this tool output.
            turns_after = sum(1 for a_idx in assistant_indices if a_idx > idx)
            is_superseded_err = (
                _is_failed_tool_output(msg.content)
                and len(msg.content) >= 350
                and turns_after >= 1
                and last_success_tool_idx > idx
            )
            if not is_superseded_err and len(msg.content) < self.fold_min_chars:
                folded.append(msg)
                continue

            if is_superseded_err:
                min_age = 1
            elif _is_active_source_code_read(msg):
                if est is None:
                    est = estimate_messages_tokens(messages)
                min_age = (
                    self.fold_after_turns
                    if (self.code_pressure_tokens > 0 and est >= self.code_pressure_tokens)
                    else self.code_fold_after_turns
                )
            else:
                min_age = self.fold_after_turns

            if turns_after < min_age or num_turns == 0:
                if (
                    msg.name == "read_files"
                    and num_turns > 0
                    and turns_after >= self.fold_after_turns
                    and _is_active_source_code_read(msg)
                ):
                    new_content, sec_saved_chars, sec_folds = self._fold_mixed_noise_sections(msg.content)
                    if sec_folds > 0:
                        self.total_chars_saved += sec_saved_chars
                        self.total_folds += sec_folds
                        tokens_saved += max(0, estimate_tokens(msg.content) - estimate_tokens(new_content))
                        folded.append(
                            ChatMessage(
                                role=msg.role,
                                content=new_content,
                                name=msg.name,
                                tool_call_id=msg.tool_call_id,
                            )
                        )
                        continue
                folded.append(msg)
                continue

            # Fold aged bulky tool output into a compact receipt.
            obs = self.cache.store(
                tool_name=msg.name or "tool",
                raw_content=msg.content,
            )
            receipt = obs.to_receipt()
            saved_chars = max(0, len(msg.content) - len(receipt))
            self.total_chars_saved += saved_chars
            self.total_folds += 1
            tokens_saved += max(0, estimate_tokens(msg.content) - estimate_tokens(receipt))
            folded.append(
                ChatMessage(
                    role=msg.role,
                    content=receipt,
                    name=msg.name,
                    tool_call_id=msg.tool_call_id,
                )
            )
        return folded, tokens_saved

    def _fold_mixed_noise_sections(self, content: str) -> tuple[str, int, int]:
        """Fold individual `.log`/`.txt`/`.out`/`.err` sections (>=500 chars) while keeping `.py` hot."""
        parts = [p for p in _READ_SECTION_SPLIT_RE.split(content) if p]
        if len(parts) < 2:
            return content, 0, 0
        out_parts: list[str] = []
        saved_chars = 0
        folds = 0
        for part in parts:
            stripped_part = part.rstrip("\n")
            nl_idx = stripped_part.find("\n")
            if nl_idx == -1 or not stripped_part.startswith("=== "):
                out_parts.append(stripped_part)
                continue
            hdr_line = stripped_part[:nl_idx]
            body = stripped_part[nl_idx + 1 :]
            if body.startswith("[Folded log section -> obs_"):
                out_parts.append(stripped_part)
                continue
            m = _HEADER_PATH_RE.match(hdr_line)
            raw_path = m.group(1).strip() if m else ""
            dot = raw_path.rfind(".")
            ext = raw_path[dot:].lower() if dot != -1 else ""
            if ext in _NOISE_EXTS and len(body) >= 500:
                obs = self.cache.store(tool_name="read_files", raw_content=stripped_part)
                replacement_sec = (
                    f"=== {raw_path} ===\n"
                    f"[Folded log section -> {obs.cache_id}; call expand_observation('{obs.cache_id}') if needed]"
                )
                saved_chars += max(0, len(stripped_part) - len(replacement_sec))
                folds += 1
                out_parts.append(replacement_sec)
            else:
                out_parts.append(stripped_part)
        if folds == 0:
            return content, 0, 0
        trailing_nl = "\n" if content.endswith("\n") else ""
        return "\n\n".join(out_parts) + trailing_nl, saved_chars, folds

    @property
    def total_tokens_saved_est(self) -> int:
        return self.total_chars_saved // 4
