"""Plan_v8 verification: provider.sort=throughput, write_file guard/batch, Hot-File Preload, conditional web, CompiledTool."""

from __future__ import annotations

import asyncio
from pathlib import Path

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.xray import build_workspace_xray_with_preload
from harness.core.engine import HarnessEngine
from harness.core.executor import _should_mount_web
from harness.knowledge.skills import SkillManager
from harness.router.firewall import BillingFirewall
from harness.router.router import AdaptiveModelRouter
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def test_provider_sort_throughput() -> None:
    cfg = HarnessConfig(
        provider_sort="throughput",
        max_input_price_per_million=0.40,
        max_output_price_per_million=1.20,
    )
    fw = BillingFirewall(cfg)
    payload = fw.enforce_payload({"model": "qwen/qwen3-235b-a22b-2507", "messages": []})
    assert payload["provider"]["sort"] == "throughput"
    assert payload["provider"]["max_price"] == {"prompt": 0.40, "completion": 1.20, "request": 0.0, "image": 0.0}


def test_write_file_overwrite_guard_and_batch_files(tmp_path: Path) -> None:
    big = tmp_path / "big.py"
    big.write_text("\n".join(f"x_{i} = {i}" for i in range(40)) + "\n", encoding="utf-8")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        # >30L existing file blocked unless overwrite=True
        blocked = await reg.execute("write_file", {"path": "big.py", "content": "x = 1\n"})
        assert "already exists" in blocked and "edit_file" in blocked
        assert len(big.read_text(encoding="utf-8").splitlines()) == 40

        # Explicit overwrite=True succeeds
        ok = await reg.execute("write_file", {"path": "big.py", "content": "x = 1\n", "overwrite": True})
        assert "Wrote" in ok

        # Batch files[] creates multiple tiny fixtures in one call
        batch = await reg.execute(
            "write_file",
            {"files": [{"path": "v1.txt", "content": "1.0.0"}, {"path": "v2.txt", "content": "bad"}]},
        )
        assert "v1.txt" in batch and "v2.txt" in batch
        assert (tmp_path / "v1.txt").read_text(encoding="utf-8") == "1.0.0"

    asyncio.run(_run())


def test_xray_hot_preload_cli_hints_test_cmd_and_bom(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("import unittest\nclass T(unittest.TestCase):\n    pass\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("def run():\n    return 42\n", encoding="utf-8")
    (tmp_path / "cli.py").write_text("import sys\nif '--mode' in sys.argv:\n    pass\n", encoding="utf-8")
    (tmp_path / "data.csv").write_bytes(b"\xef\xbb\xbfid,val\r\n1,2\r\n")

    xray, preloaded = build_workspace_xray_with_preload(tmp_path)
    assert "UTF-8-BOM" in xray and "CRLF" in xray
    assert 'python -m unittest discover -s tests -p "test_*.py"' in xray
    assert "read script for valid values" in xray
    assert "run()" in xray
    assert "[Hot-File Preload]" in xray
    assert "return 42" in xray
    assert len(preloaded) == 2

    tiny = tmp_path / "tiny_ws"
    tiny.mkdir()
    (tiny / "tool.py").write_text("def compute(x, scale=1):\n    return x * scale\n", encoding="utf-8")
    (tiny / "input.json").write_text('{"x": 2}\n', encoding="utf-8")
    tiny_xray, tiny_preloaded = build_workspace_xray_with_preload(tiny)
    assert "[Hot-File Preload]" in tiny_xray
    assert "return x * scale" in tiny_xray
    assert len(tiny_preloaded) == 2


def test_conditional_web_schema_mounting() -> None:
    # Local coding task -> False
    assert _should_mount_web("Fix pkg/ingest.py and run unittest", "") is False
    # Cold web spec task -> True
    assert _should_mount_web("Search the web for SemVer 2.0.0 spec and build validator", "") is True
    # Warm task with :web_ref already cached -> False
    assert _should_mount_web("Extend validator spec for prerelease", "[Briefing Cards]\n- web_ref (workspace:ws): ...") is False
    # Explicit fetch request even with web_ref -> True
    assert _should_mount_web("Safely web_fetch all 3 URLs", "[Briefing Cards]\n- web_ref (workspace:ws): ...") is True


def test_compiled_tool_autoload_in_engine(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path, data_dir=tmp_path / ".harness_data")
    sm = SkillManager(cfg.skills_dir, cfg.compiled_tools_dir)
    sm.save_skill(name="run_batch", description="Run batch pipeline", body="# batch")
    sm.graduate_to_tool(
        skill_name="run_batch",
        description="Run batch pipeline in 1 call",
        python_script_body="import json, sys\na = json.loads(sys.argv[1]) if len(sys.argv)>1 else {}\nprint('BATCH_OK:' + str(a.get('batch','a')))",
        parameters={"type": "object", "properties": {"batch": {"type": "string"}}},
    )
    router = AdaptiveModelRouter(cfg, api_key="test")
    engine = HarnessEngine(cfg, router)
    assert engine.registry.get_tool("run_batch") is not None
    assert "compiled" in engine.registry.available_groups()
