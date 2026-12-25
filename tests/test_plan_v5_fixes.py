"""Plan_v5 verification: keep-alive reuse, PS 5.1 &&/python3, fuzzy edit_file, web_ref & X-Ray flags."""

from __future__ import annotations

import asyncio
from pathlib import Path

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.xray import build_workspace_xray
from harness.core.executor import StepReceipt, ToolEvent
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever, Librarian
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.router.router import AdaptiveModelRouter
from harness.tools.core_tools import _normalize_win_python, _split_ps_and_chains, register_core_tools
from harness.tools.registry import ToolRegistry


def test_router_keep_alive_client_reuse() -> None:
    cfg = HarnessConfig()
    router = AdaptiveModelRouter(cfg, api_key="test-key")
    c1 = router._get_http_client()
    c2 = router._get_http_client()
    assert c1 is c2
    asyncio.run(router.aclose())


def test_powershell_chain_split_and_python3_rewrite(tmp_path: Path) -> None:
    assert _split_ps_and_chains("echo one && echo two") == ["echo one", "echo two"]
    assert _split_ps_and_chains("echo 'a && b' && echo c") == ["echo 'a && b'", "echo c"]
    import os

    norm = _normalize_win_python("python3 script.py --flag")
    expected = "python script.py --flag" if os.name == "nt" else "python3 script.py --flag"
    assert norm == expected

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache(), sandbox_mode=True)

    async def _run() -> None:
        out = await reg.execute("run_command", {"commands": ["echo FIRST && echo SECOND"]})
        assert "FIRST" in out and "SECOND" in out
        assert out.count("[exit=0]") == (2 if os.name == "nt" else 1)

        # Halts on first non-zero exit (PowerShell returns exit=1 for non-zero child under -Command)
        out_fail = await reg.execute("run_command", {"commands": ["python -c \"import sys; sys.exit(3)\" && echo NEVER"]})
        assert "[exit=0]" not in out_fail
        out_body = out_fail.split("\n", 1)[1] if "\n" in out_fail else out_fail
        assert "NEVER" not in out_body

    asyncio.run(_run())


def test_fuzzy_edit_file_content_alias_and_nearby_lines(tmp_path: Path) -> None:
    target_file = tmp_path / "sample.py"
    target_file.write_bytes(b"def compute(x):   \r\n    return x + 1\r\n")

    reg = ToolRegistry()
    register_core_tools(reg, tmp_path, ObservationCache())

    async def _run() -> None:
        # Trailing-whitespace + CRLF normalized match
        res = await reg.execute(
            "edit_file",
            {"path": "sample.py", "target": "def compute(x):\n    return x + 1", "replacement": "def compute(x):\n    return x + 2"},
        )
        assert "match=rstrip" in res
        assert "x + 2" in target_file.read_text(encoding="utf-8")

        # Mismatch returns nearby lines
        miss = await reg.execute(
            "edit_file",
            {"path": "sample.py", "target": "def compute(y):\n    return y * 99", "replacement": "pass"},
        )
        assert "Context window" in miss
        assert "def compute(x):" in miss

        # `write_file` creates new files cleanly
        wf = await reg.execute("write_file", {"path": "alias.txt", "content": "hi alias"})
        assert "Wrote 8 chars" in wf
        assert (tmp_path / "alias.txt").read_text(encoding="utf-8") == "hi alias"

    asyncio.run(_run())


def test_web_fetch_only_web_ref_and_unconditional_verified_cmd(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    cards = BriefingCardManager(store, tmp_path / "cards")
    pitfalls = PitfallLedger(store)
    skills = SkillManager(tmp_path / "skills", tmp_path / "compiled", store=store)
    librarian = Librarian(store, cards, pitfalls, skills)
    retriever = KnowledgeRetriever(cards, pitfalls, skills)

    receipt = StepReceipt(
        step_index=1,
        profile="builder",
        objective="Check spec and verify",
        summary="OK",
        tool_events=[
            ToolEvent("web_search", {"query": "semver"}, "1. Raw search URL https://junk.example.com/list", False),
            ToolEvent(
                "web_fetch",
                {"url": "https://semver.org"},
                '<untrusted_web_content source="https://semver.org">\nSemVer Rule 9: Pre-release uses hyphen.\nNo leading zeros in numeric ids.\n</untrusted_web_content>',
                False,
            ),
            # 0 failures! Verified command must STILL be saved unconditionally!
            ToolEvent("run_command", {"commands": ["python release_check.py --profile=prod-check"]}, "[exit=0]\nRELEASE_GUARD_OK", False),
        ],
    )
    librarian.consolidate(user_request="Fix release", receipts=[receipt], workspace_name="ws5")

    briefing, _ = retriever.build_briefing(query="extend prerelease support", workspace_name="ws5")
    assert "Pre-release uses hyphen" in briefing
    assert "junk.example.com" not in briefing
    assert "release_check.py --profile=prod-check" in briefing
    store.close()


def test_xray_cli_flags_and_tiny_workspace_mode(tmp_path: Path) -> None:
    (tmp_path / "runner.py").write_text(
        "import sys\ndef main():\n    if '--profile=prod-check' not in sys.argv:\n        pass\n    if '--strict' not in sys.argv:\n        pass\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("# Tiny\n", encoding="utf-8")
    tiny_xray = build_workspace_xray(tmp_path)
    header = tiny_xray.splitlines()[0]
    assert header.startswith("[Files:")
    assert "--profile" in header
    assert "--strict" in header
    assert len(header) < 160
