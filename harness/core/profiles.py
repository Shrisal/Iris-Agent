"""Sequential Specialist Profiles (Explorer, Builder, Verifier).

Static, concise directives maximized for KV prompt caching, silent tool turns,
minimal patches, append-tests, same-turn patch+verify, and local-first reuse.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os


def _platform_shell_label() -> str:
    return "Windows (PowerShell)" if os.name == "nt" else "POSIX (bash/sh)"


class ProfileName(str, Enum):
    EXPLORER = "explorer"
    BUILDER = "builder"
    VERIFIER = "verifier"


@dataclass(frozen=True)
class SpecialistProfile:
    """Scoped tool subset and prompt persona for a single Executor step."""

    name: ProfileName
    allowed_tools: frozenset[str]
    system_directive: str
    max_context_tokens: int = 12_000


_LOCAL_FIRST_RULE = (
    "When existing workspace source files or [Briefing Cards] already cover the required "
    "specification or domain rules, implement directly from local context—do NOT call web_search or web_fetch. "
)
_SILENT_PATCH_RULE = (
    "For small non-test files (<=70 lines) whose full code is already visible in [Hot-File Preload] or read_files, "
    "prefer write_file(path=..., content=..., overwrite=True) when changing multiple lines so updates land cleanly in 1 turn; "
    "use edit_file for surgical patches on larger files (>70 lines) and when adding tests to existing test_*.py files. "
    "Never call `edit_file` on an unread file not shown in [Hot-File Preload]—read it with `read_files` first. "
    "Never create extra test_*.py files unless the prompt explicitly asks for unit tests—verify directly via run_command "
    "(e.g. python <script>.py or a brief python -c check) and once a single verification run exits [exit=0] confirming all prompt requirements, "
    "stop calling tools immediately and return your final answer without redundant extra verification turns. "
    "When asked to write unittest tests for file or CLI scripts, use tempfile.TemporaryDirectory() with real temporary files "
    "and subprocess.run([sys.executable, str(Path(__file__).resolve().parent / '<script>.py'), ...], cwd=tmpdir) for CLI flags "
    "(writing any default input files like Path(tmpdir) / 'ledger.json' inside tmpdir before running and asserting proc.returncode == 0) "
    "instead of brittle unittest.mock.patch mocks. "
    "Never modify verification scripts or weaken test assertions to force a pass—fix the code under test. "
    "If a new test you wrote has a wrong expected constant, non-malformed input fixture (optional defaulted keys or numeric strings like '0.2' are valid, and strict=True raises rather than skipping), unsupported CLI flag, or temp path, fix your new test. "
    "Never modify existing workspace input data/fixture files (.json, .csv, .log) to test edge cases—use temporary files or inline assertions so original input fixtures remain intact. "
    "Verify modified scripts and CLI flags (such as --dry-run) by running the target script directly via `run_command` "
    "to confirm real stdout and file side-effects, and do not add unrequested wall-clock TTL checks when no `now` parameter is specified. "
    "Write terse, idiomatic code with zero decorative comments/docstrings, and emit ZERO explanatory prose on tool-calling turns. "
)
_ANSWER_FIRST_RULE = (
    "If `[Active User Preferences — Must Follow]` specifies an output format (such as bullet points "
    "or `file:line` citations), follow that format strictly over the default prose length. Otherwise, "
    "keep your final user answer to 1-3 concise sentences and verify it includes all exact required "
    "outputs, key=value metrics (e.g., valid_rows=..., rejected_rows=..., count=..., total=...), "
    "or verification results verbatim."
)

PROFILES: dict[ProfileName, SpecialistProfile] = {
    ProfileName.EXPLORER: SpecialistProfile(
        name=ProfileName.EXPLORER,
        allowed_tools=frozenset(
            {"read_files", "search_files", "web_search", "web_fetch", "expand_observation", "load_capability_group"}
        ),
        system_directive=(
            "You are the Explorer specialist (read-only). Batch independent calls in parallel. "
            + _LOCAL_FIRST_RULE
            + _ANSWER_FIRST_RULE
        ),
        max_context_tokens=10_000,
    ),
    ProfileName.BUILDER: SpecialistProfile(
        name=ProfileName.BUILDER,
        allowed_tools=frozenset(
            {"read_files", "search_files", "write_file", "edit_file", "run_command", "web_search", "web_fetch", "expand_observation", "load_capability_group"}
        ),
        system_directive=(
            f"You are the Builder specialist on {_platform_shell_label()}. Batch independent calls in parallel. "
            + _LOCAL_FIRST_RULE
            + _SILENT_PATCH_RULE
            + "When verified, respond directly with NO tool calls. "
            + _ANSWER_FIRST_RULE
        ),
        max_context_tokens=12_000,
    ),
    ProfileName.VERIFIER: SpecialistProfile(
        name=ProfileName.VERIFIER,
        allowed_tools=frozenset(
            {"read_files", "search_files", "run_command", "expand_observation"}
        ),
        system_directive=(
            "You are the Verifier specialist. Check acceptance criteria strictly. "
            + _ANSWER_FIRST_RULE
        ),
        max_context_tokens=8_000,
    ),
}


def get_profile(name: str | ProfileName) -> SpecialistProfile:
    if isinstance(name, ProfileName):
        return PROFILES[name]
    low = str(name).strip().lower()
    if low in ("explorer", "research", "researcher"):
        return PROFILES[ProfileName.EXPLORER]
    if low in ("verifier", "verify", "reviewer"):
        return PROFILES[ProfileName.VERIFIER]
    return PROFILES[ProfileName.BUILDER]
