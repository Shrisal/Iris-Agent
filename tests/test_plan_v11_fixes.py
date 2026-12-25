"""Plan_v11 verification tests: signed-delta indent, 260L recovery, Python-count Hot-File Preload."""

from __future__ import annotations

import asyncio
from pathlib import Path

from harness.context.cache import ObservationCache
from harness.context.xray import build_workspace_xray_with_preload
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_signed_delta_indent_mixed_if_elif_else_patch(tmp_path: Path) -> None:
    src = (
        "def classify(x):\n"
        "    if x > 0:\n"
        "        return 'pos'\n"
        "    elif x == 0:\n"
        "        return 'zero'\n"
        "    else:\n"
        "        return 'neg'\n"
    )
    f = tmp_path / "cls.py"
    f.write_text(src, encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        # Target starts at deeper 8-space line (`return 'pos'`) and includes outer 4-space `elif`!
        # Model strips 4 spaces uniformly from both target and replacement.
        out = await reg.execute(
            "edit_file",
            {
                "path": "cls.py",
                "target": "    return 'pos'\nelif x == 0:\n    return 'zero'",
                "replacement": "    return 'positive'\nelif x == 0:\n    return 'zero_val'",
            },
        )
        assert out.startswith("Updated cls.py")
        updated = f.read_text(encoding="utf-8")
        assert "        return 'positive'\n    elif x == 0:\n        return 'zero_val'" in updated

        # Raw replacement already indented at file depth (target line 1 lost indent) should also succeed!
        out2 = await reg.execute(
            "edit_file",
            {
                "path": "cls.py",
                "target": "return 'zero_val'\n    else:\n        return 'neg'",
                "replacement": "        return 'z'\n    else:\n        return 'negative'",
            },
        )
        assert out2.startswith("Updated cls.py")
        updated2 = f.read_text(encoding="utf-8")
        assert "        return 'z'\n    else:\n        return 'negative'" in updated2

    asyncio.run(_run())


def test_unread_file_auto_recovery_up_to_260_lines(tmp_path: Path) -> None:
    f = tmp_path / "medium.py"
    f.write_text("\n".join(f"x_{i} = {i}" for i in range(220)) + "\n", encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        out = await reg.execute(
            "edit_file",
            {"path": "medium.py", "target": "DOES_NOT_EXIST", "replacement": "y = 1"},
        )
        assert "Full numbered file (220 lines)" in out
        assert "220: x_219 = 219" in out

    asyncio.run(_run())


def test_python_count_hot_preload_ignores_data_files_and_supports_warm_hot_set(tmp_path: Path) -> None:
    # 2 .py files (tiny) + 6 data/fixture files -> MUST still preload both .py files!
    small = tmp_path / "small_etl"
    small.mkdir()
    (small / "etl.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (small / "verify.py").write_text("def check():\n    return True\n", encoding="utf-8")
    for i in range(6):
        (small / f"data_{i}.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    xray_small, preloaded_small = build_workspace_xray_with_preload(small)
    assert "[Hot-File Preload]" in xray_small
    assert len(preloaded_small) == 2

    # 5 .py files (>3) without hot_files -> NO preload
    large = tmp_path / "large_repo"
    (large / "pkg").mkdir(parents=True)
    for ch in ("a", "b", "c", "d", "e"):
        (large / "pkg" / f"mod_{ch}.py").write_text(f"def fn_{ch}():\n    return '{ch}'\n", encoding="utf-8")

    xray_cold, preloaded_cold = build_workspace_xray_with_preload(large)
    assert "[Hot-File Preload]" not in xray_cold
    assert preloaded_cold == []

    # Same 5 .py file workspace WITH hot_files=["pkg/mod_a.py"] -> preload ONLY mod_a.py
    xray_warm, preloaded_warm = build_workspace_xray_with_preload(large, hot_files=["pkg/mod_a.py"])
    assert "[Hot-File Preload]" in xray_warm
    assert "def fn_a():" in xray_warm
    assert "def fn_b():" not in xray_warm.split("[Hot-File Preload]")[1]
    assert len(preloaded_warm) == 1
