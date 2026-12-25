"""Plan_v6 verification: truncated JSON detection, self-healing edit_file, normative web_ref, catalog cache, direct Python."""

from __future__ import annotations

import asyncio
from pathlib import Path

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.knowledge.librarian import _clean_web_fetch_body
from harness.router.catalog import CatalogDiscovery
from harness.router.firewall import BillingFirewall
from harness.router.shim import ToolCallShim
from harness.tools.core_tools import _try_direct_python_argv, register_core_tools
from harness.tools.registry import ToolRegistry


def test_truncated_native_tool_json_detected() -> None:
    calls = ToolCallShim.parse_native_tool_calls(
        [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "edit_file", "arguments": '{"path": "a.py", "create_content": "def x('},
            }
        ],
        finish_reason="length",
    )
    assert len(calls) == 1
    assert calls[0].parse_error is not None
    assert "truncated" in calls[0].parse_error.lower()

    ok_calls = ToolCallShim.parse_native_tool_calls(
        [{"id": "call_2", "type": "function", "function": {"name": "read_files", "arguments": '{"paths": ["a.py"]}'}}]
    )
    assert ok_calls[0].parse_error is None
    assert ok_calls[0].arguments == {"paths": ["a.py"]}


def test_self_healing_edit_file_indent_range_and_empty_path(tmp_path: Path) -> None:
    f = tmp_path / "mod.py"
    lines = ["class Svc:", "    def run(self):", "        val = 10", "        return val"] + [f"    # pad {i}" for i in range(25)]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        # Empty path rejected cleanly (never resolves to workspace dir!)
        empty = await reg.execute("edit_file", {"path": ""})
        assert "missing `path`" in empty

        # Uniform leading-indentation offset fallback (dedented target matches uniquely inside run())
        res = await reg.execute(
            "edit_file",
            {"path": "mod.py", "target": "val = 10\nreturn val", "replacement": "val = 42\nreturn val"},
        )
        assert "match=dedent" in res
        assert "        val = 42\n        return val" in f.read_text(encoding="utf-8")

        # Miss on unread file <=160 lines returns full numbered file immediately
        miss1 = await reg.execute("edit_file", {"path": "mod.py", "target": "val = DOES_NOT_EXIST", "replacement": "x"})
        assert "Context window" in miss1 or "Full numbered file" in miss1

    asyncio.run(_run())


def test_normative_web_ref_compact() -> None:
    raw = (
        '<untrusted_web_content source="https://semver.org">\n'
        "Home\nAbout\nMenu\n"
        "A normal version number MUST take the form X.Y.Z where X, Y, and Z are non-negative integers.\n"
        "Leading zero MUST NOT appear in numeric identifiers.\n"
        "This paragraph is just filler marketing prose about how cool websites are.\n"
        "Pre-release version MAY be denoted by appending a hyphen.\n"
        + ("Filler sentence with no normative rule at all. " * 30)
        + "\n</untrusted_web_content>"
    )
    digest = _clean_web_fetch_body(raw, max_chars=700)
    assert len(digest) <= 700
    assert "MUST take the form X.Y.Z" in digest
    assert "Leading zero MUST NOT" in digest
    assert "Pre-release version MAY" in digest
    assert "Home" not in digest


def test_catalog_disk_cache_roundtrip_and_lock1(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        data_dir=tmp_path,
        max_input_price_per_million=0.40,
        max_output_price_per_million=1.20,
    )
    fw = BillingFirewall(cfg)
    cat = CatalogDiscovery(cfg, fw, api_key="test")
    report = cat.build_report_from_payloads(
        [
            {
                "id": "qwen/qwen3-235b-a22b-2507",
                "context_length": 262144,
                "pricing": {"prompt": "0.00000008", "completion": "0.00000044"},
                "supported_parameters": ["tools"],
            }
        ]
    )
    cat.save_disk_cache(report)
    assert cat.cache_path is not None and cat.cache_path.is_file()

    # Load into fresh CatalogDiscovery -> passes Lock 1 re-validation
    cat2 = CatalogDiscovery(cfg, fw, api_key="test")
    loaded = cat2.load_disk_cache()
    assert loaded is not None
    assert [m.model_id for m in loaded.qualifying_models] == ["qwen/qwen3-235b-a22b-2507"]


def test_direct_python_fast_path_on_windows(tmp_path: Path) -> None:
    argv = _try_direct_python_argv("python -m unittest discover -s tests")
    assert argv is not None
    assert argv[1:] == ["-m", "unittest", "discover", "-s", "tests"]
    # Shell metacharacters must fall back to PowerShell
    assert _try_direct_python_argv("python a.py | findstr ok") is None
    assert _try_direct_python_argv("python a.py > out.txt") is None
    assert _try_direct_python_argv("Get-ChildItem") is None

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), sandbox_mode=True)

    async def _run() -> None:
        out = await reg.execute("run_command", {"commands": ['python -c "print(12345)"']})
        assert "[exit=0]" in out
        assert "12345" in out

    asyncio.run(_run())
