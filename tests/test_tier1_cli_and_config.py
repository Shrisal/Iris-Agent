"""Tier 1 tests: YAML helper, ~/.iris ConfigManager, env loader, CLI subcommands, and slash commands."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from harness.cli.app import HarnessApp
from harness.cli.commands import COMMAND_LOOKUP, COMMAND_REGISTRY, filter_commands, format_help
from harness.cli.main import main as cli_main
from harness.config.env_loader import discover_env_files, load_api_key, save_env_secret
from harness.config.manager import ConfigManager
from harness.config.settings import HarnessConfig
from harness.config.yaml_simple import dump_yaml, load_yaml
from harness.context.redactor import SecretRedactor


def test_yaml_roundtrip_and_comments() -> None:
    sample = """
# comment line
model:
  default: "qwen/qwen3-235b-a22b-2507"
  provider_sort: null
budget:
  daily_cap_usd: 0.5
  max_retries: 4
display:
  timestamps: true
tools:
  disabled:
    - web_search
    - web_fetch
"""
    parsed = load_yaml(sample)
    assert parsed["model"]["default"] == "qwen/qwen3-235b-a22b-2507"
    assert parsed["model"]["provider_sort"] is None
    assert parsed["budget"]["daily_cap_usd"] == 0.5
    assert parsed["budget"]["max_retries"] == 4
    assert parsed["display"]["timestamps"] is True
    assert parsed["tools"]["disabled"] == ["web_search", "web_fetch"]

    dumped = dump_yaml(parsed)
    reparsed = load_yaml(dumped)
    assert reparsed == parsed


def test_config_manager_and_hermes_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iris_home = tmp_path / ".iris"
    monkeypatch.setenv("IRIS_HOME", str(iris_home))

    cm = ConfigManager()
    assert cm.home == iris_home.resolve()
    assert cm.check() == []

    cm.set("budget.daily_cap_usd", "0.75")
    cm.set("display.skin", "midnight")
    assert cm.config_path.is_file()

    cm2 = ConfigManager(iris_home=iris_home)
    assert cm2.get("budget.daily_cap_usd") == 0.75
    assert cm2.get("display.skin") == "midnight"

    cfg = HarnessConfig(workspace_dir=tmp_path)
    cm2.apply_to_harness_config(cfg)
    assert cfg.daily_cap_usd == 0.75

    # Simulate Hermes home directory with config + skill
    hermes_home = tmp_path / ".hermes"
    (hermes_home / "skills" / "demo-skill").mkdir(parents=True)
    (hermes_home / "config.yaml").write_text(
        "model:\n  default: deepseek/deepseek-v3.2\ndisplay:\n  personality: concise\n",
        encoding="utf-8",
    )
    (hermes_home / "skills" / "demo-skill" / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo imported skill\n---\n# Demo\n",
        encoding="utf-8",
    )

    summary = cm2.import_from_hermes(hermes_home)
    assert summary["found"] is True
    assert "model.default" in summary["imported_keys"]
    assert "demo-skill" in summary["imported_skills"]
    assert cm2.get("model.default") == "deepseek/deepseek-v3.2"
    assert (iris_home / "skills" / "demo-skill" / "SKILL.md").is_file()


def test_env_loader_checks_iris_home_and_save_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iris_home = tmp_path / ".iris"
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("IRIS_HOME", str(iris_home))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)

    fake_key = "sk-or-v1-TIER1HOMEKEY00000000000000"
    redactor = SecretRedactor()
    saved_path = save_env_secret("OPENROUTER_API_KEY", fake_key, redactor=redactor)
    assert saved_path == (iris_home / ".env").resolve()
    assert redactor.contains_secret(fake_key)

    found = discover_env_files(ws)
    assert saved_path in found

    key, source = load_api_key(workspace_dir=ws, redactor=SecretRedactor())
    assert key == fake_key
    assert source is not None and "OPENROUTER_API_KEY" in source


def test_command_registry_and_slash_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iris_home = tmp_path / ".iris"
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("IRIS_HOME", str(iris_home))

    assert len(COMMAND_REGISTRY) >= 35
    assert COMMAND_LOOKUP["reset"].name == "new"
    assert COMMAND_LOOKUP["compact"].name == "compress"
    assert COMMAND_LOOKUP["knowledge"].name == "memory"
    assert COMMAND_LOOKUP["commands"].name == "help"
    assert "Session" in format_help()
    assert any(c.name == "model" for c in filter_commands("mod"))

    app = HarnessApp(workspace_dir=ws, iris_home=iris_home)

    async def _run() -> None:
        assert "Started new session" in await app.handle_command("/new my-work")
        assert "my-work" in await app.handle_command("/title")
        assert "Set session goal" in await app.handle_command("/goal ship v0.2.0")
        assert "ship v0.2.0" in await app.handle_command("/goal show")
        assert "Queued prompt #1" in await app.handle_command("/queue check tests")
        assert "check tests" in await app.handle_command("/queue list")
        assert "Removed queued prompt" in await app.handle_command("/queue rm 1")
        assert "midnight" in await app.handle_command("/skin midnight")
        assert "concise" in await app.handle_command("/personality concise")
        assert "high" in await app.handle_command("/reasoning high")
        assert "ON" in await app.handle_command("/timestamps")
        assert "OFF" in await app.handle_command("/statusbar")
        assert "verbose" in await app.handle_command("/verbose")
        assert "yolo" in await app.handle_command("/yolo")
        assert "strict" in await app.handle_command("/approvals strict")
        assert "Saved preference" in await app.handle_command("/learn always cite file:line")
        assert "Removed 1" in await app.handle_command("/forget cite")
        assert "code-review" in await app.handle_command("/skills list")
        assert "Iris Agent v" in await app.handle_command("/version")
        assert "AGENTS.md" in await app.handle_command("/init")
        assert (ws / "AGENTS.md").is_file()

        # Save, list, load, delete session
        app.session.record_turn("hello", "world")
        saved_out = await app.handle_command("/save")
        assert "Saved session to" in saved_out
        assert app.session_id in await app.handle_command("/sessions list")
        old_id = app.session_id
        await app.handle_command("/new")
        assert f"Loaded session {old_id}" in await app.handle_command(f"/sessions load {old_id}")
        assert f"Deleted session {old_id}" in await app.handle_command(f"/sessions delete {old_id}")

        # Backup create & list
        assert "Created backup" in await app.handle_command("/backup create pre-test")
        assert "pre-test" in await app.handle_command("/backup list")

        # Bang shell
        bang = await app.handle_command("!echo iris-bang-ok")
        assert "iris-bang-ok" in bang

    asyncio.run(_run())


def test_cli_subcommands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    iris_home = tmp_path / ".iris"
    monkeypatch.setenv("IRIS_HOME", str(iris_home))

    assert cli_main(["version"]) == 0
    assert "Iris Agent v" in capsys.readouterr().out

    assert cli_main(["setup", "--non-interactive", "--daily-cap", "0.42", "--skin", "matrix"]) == 0
    capsys.readouterr()

    assert cli_main(["config", "get", "budget.daily_cap_usd"]) == 0
    assert "0.42" in capsys.readouterr().out

    assert cli_main(["config", "set", "display.skin", "amber"]) == 0
    capsys.readouterr()
    assert cli_main(["config", "get", "display.skin"]) == 0
    assert "amber" in capsys.readouterr().out

    assert cli_main(["config", "check"]) == 0
    assert "Config OK" in capsys.readouterr().out

    assert cli_main(["doctor"]) == 0
    assert "Iris Agent v" in capsys.readouterr().out

    assert cli_main(["skills", "list"]) == 0
    assert "code-review" in capsys.readouterr().out
