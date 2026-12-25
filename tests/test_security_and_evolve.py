"""Unit tests for Phase 5.1 (Tiered Approvals + Docker/WSL2 Sandbox) and Phase 5.2 (`iris evolve`)."""

from __future__ import annotations

from pathlib import Path

from harness.knowledge.evolve import SkillEvolutionEngine
from harness.knowledge.store import KnowledgeStore
from harness.security.approvals import ApprovalEngine
from harness.security.sandbox import build_docker_command, build_wsl2_command


def test_approval_engine_all_modes_and_policy_toml(tmp_path: Path) -> None:
    smart = ApprovalEngine(mode="smart")
    assert smart.evaluate("read_files", read_only=True).allowed is True
    assert smart.evaluate("edit_file", {"path": "a.py"}).allowed is True
    d_rm = smart.evaluate("run_command", {"commands": ["rm -rf /tmp/x"]})
    assert d_rm.allowed is False and d_rm.requires_prompt is True

    manual = ApprovalEngine(mode="manual")
    assert manual.evaluate("read_files", read_only=True).allowed is True
    assert manual.evaluate("edit_file", {"path": "a.py"}).requires_prompt is True

    auto_safe = ApprovalEngine(mode="auto-safe")
    assert auto_safe.evaluate("edit_file", {"path": "a.py"}).allowed is True
    assert auto_safe.evaluate("run_command", {"commands": ["git push --force"]}).requires_prompt is True

    pol = tmp_path / "iris-policy.toml"
    pol.write_text('[policy]\nallow = ["edit_file"]\nblock = ["run_command"]\n', encoding="utf-8")
    strict = ApprovalEngine(mode="strict-ci", policy_path=pol)
    assert strict.evaluate("edit_file", {"path": "a.py"}).allowed is True
    assert strict.evaluate("run_command", {"commands": ["echo hi"]}).allowed is False


def test_docker_and_wsl2_sandbox_builders(tmp_path: Path) -> None:
    dcmd = build_docker_command(tmp_path, "pytest -q")
    assert dcmd[0] == "docker"
    assert "--cap-drop=ALL" in dcmd
    assert "--security-opt=no-new-privileges" in dcmd
    assert "--network=none" in dcmd

    wcmd = build_wsl2_command(tmp_path, "pytest -q")
    assert wcmd[0] == "wsl" and "pytest -q" in wcmd


def test_skill_evolution_draft_prune_graduate_and_export(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "kb.db")
    store.upsert(record_id="p1", kind="pitfall", scope="global", title="UTF-8 CSV Fix", content="Always use encoding=utf-8", confidence=0.9)
    with store._lock:  # noqa: SLF001
        store._conn.execute("UPDATE records SET hits = 3 WHERE record_id = 'p1'")  # noqa: SLF001
        store._conn.commit()  # noqa: SLF001
    store.upsert(record_id="old1", kind="card", scope="global", title="Stale note", content="old", confidence=0.1)

    evo = SkillEvolutionEngine(store, tmp_path / "skills", tmp_path / "compiled")
    drafted = evo.draft_from_pitfalls(min_hits=2)
    assert len(drafted) == 1 and drafted[0].is_file()

    pruned = evo.prune_stale(min_confidence=0.35)
    assert pruned == 1

    not_yet = evo.graduate_skill("csv_fix", success_count=2)
    assert not_yet["graduated"] is False

    grad = evo.graduate_skill("csv_fix", success_count=3)
    assert grad["graduated"] is True
    assert Path(grad["tool_path"]).is_file()
    assert Path(grad["test_path"]).is_file()

    exported = evo.export_hermes_skills(tmp_path / "hermes_skills")
    assert "utf-8_csv_fix" in exported
    store.close()
