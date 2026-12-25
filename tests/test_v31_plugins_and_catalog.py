"""Unit tests for Plan_v31 Step 3: Commit-pinned Plugin Registry, 26 built-ins & 50-server MCP catalog."""

from __future__ import annotations

from pathlib import Path

from harness.mcp.catalog import MCP_CATALOG, build_config_from_catalog, search_mcp_catalog
from harness.plugins.builtin_catalog import BUILTIN_PLUGINS
from harness.plugins.manager import PluginManager


def test_26_builtin_plugins_and_200_plugin_fts5_zero_bloat(tmp_path: Path) -> None:
    assert len(BUILTIN_PLUGINS) == 26
    pm = PluginManager(tmp_path / ".iris")
    names = {p["name"] for p in pm.list_plugins()}
    assert {"github", "home-assistant", "spotify", "notion", "obsidian"}.issubset(names)

    # Index 180 additional plugins and confirm fast FTS5 search
    for i in range(180):
        pm.index_plugin(
            name=f"extra_plugin_{i:03d}",
            category="community",
            description=f"Community helper integration number {i}",
            source="community",
        )
    assert len(pm.list_plugins()) >= 206
    hits = pm.search("spotify playback")
    assert hits and hits[0]["name"] == "spotify"
    pm.close()


def test_plugin_install_lockfile_sha256_and_tamper_detection(tmp_path: Path) -> None:
    pdir = tmp_path / "my_plug"
    pdir.mkdir()
    (pdir / "iris-plugin.toml").write_text(
        '[plugin]\nname = "demo-plug"\nversion = "1.2.0"\ncategory = "devops"\ndescription = "Demo plugin"\n'
        '[permissions]\nenv_allowlist = ["DEMO_TOK"]\nallowed_domains = ["api.demo.test"]\n',
        encoding="utf-8",
    )
    (pdir / "main.py").write_text("print('ok')\n", encoding="utf-8")

    pm = PluginManager(tmp_path / ".iris")
    manifest = pm.install_local_plugin(pdir, commit_sha="deadbeef")
    assert manifest.name == "demo-plug" and manifest.commit_sha == "deadbeef"
    assert pm.verify_lockfile()["ok"] is True

    # Tamper with installed file -> lockfile verification catches it
    installed_main = tmp_path / ".iris" / "plugins" / "demo-plug" / "main.py"
    installed_main.write_text("print('tampered')\n", encoding="utf-8")
    check = pm.verify_lockfile()
    assert check["ok"] is False and check["tampered"][0]["reason"] == "sha256_mismatch"

    # agentskills.io SKILL.md install
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text("# Demo Skill\n", encoding="utf-8")
    res = pm.install_agentskill(skill_md, name="demo-skill", commit_sha="abc123")
    assert Path(res["path"]).is_dir() and len(res["sha256"]) == 64

    assert pm.remove_plugin("demo-plug") is True
    pm.close()


def test_50_server_mcp_catalog() -> None:
    assert len(MCP_CATALOG) == 50
    matches = search_mcp_catalog("postgres")
    assert matches and matches[0]["slug"] == "postgres"
    cfg = build_config_from_catalog("github")
    assert cfg is not None and cfg.transport == "http" and "github" in cfg.url
