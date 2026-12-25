"""Tier 2B tests: IrisTUI themes, banner, status bar, fuzzy palette, and markdown rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.cli.app import HarnessApp
from harness.cli.tui import THEMES, IrisTUI, get_theme, render_markdown


def test_tui_themes_and_rendering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iris_home = tmp_path / ".iris"
    monkeypatch.setenv("IRIS_HOME", str(iris_home))

    assert set(THEMES.keys()) == {"iris", "midnight", "matrix", "amber", "mono"}
    assert get_theme("unknown").name == "iris"

    app = HarnessApp(workspace_dir=tmp_path, iris_home=iris_home)
    tui = IrisTUI(app)

    banner = tui.format_banner()
    assert "Iris Agent v" in banner
    assert "/help" in banner

    status = tui.format_status_bar()
    assert "tok=" in status
    assert "sandbox=" in status

    palette = tui.format_palette("mod")
    assert "/model" in palette

    md_mono = render_markdown("# Heading\n```python\nx = 1\n```", theme=THEMES["mono"])
    assert "x = 1" in md_mono

    md_color = render_markdown("# Heading\n```python\nx = 1\n```", theme=THEMES["iris"])
    assert "python" in md_color
