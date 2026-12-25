"""Tier 2A tests: cross-platform POSIX and Windows shell/sandbox helpers."""

from __future__ import annotations

from pathlib import Path

from harness.core.profiles import PROFILES, ProfileName, _platform_shell_label
from harness.tools.core_tools import _check_posix_outside_paths, _try_direct_python_argv


def test_platform_shell_label_nonempty() -> None:
    label = _platform_shell_label()
    assert label in ("Windows (PowerShell)", "POSIX (bash/sh)")
    assert label in PROFILES[ProfileName.BUILDER].system_directive


def test_posix_outside_path_blocking(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    # Outside POSIX paths MUST be blocked
    assert _check_posix_outside_paths("cat /etc/passwd", ws) is not None
    assert _check_posix_outside_paths("ls /root/.ssh/id_rsa", ws) is not None

    # Allowed safe paths (/tmp and /dev/null)
    assert _check_posix_outside_paths("python app.py 2>/dev/null", ws) is None
    assert _check_posix_outside_paths("python app.py --out /tmp/result.json", ws) is None

    # URLs should not trigger false positives
    assert _check_posix_outside_paths("echo https://example.com/a/b", ws) is None


def test_direct_python_argv_works_on_current_os() -> None:
    argv = _try_direct_python_argv("python -m unittest discover -s tests")
    assert argv is not None
    assert "-m" in argv and "unittest" in argv
