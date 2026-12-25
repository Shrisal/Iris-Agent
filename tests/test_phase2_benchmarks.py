"""Unit tests for Phase 2: Real-Hermes Adapter, Local-VRAM Probe, BFCL & SWE-bench Mini."""

from __future__ import annotations

from pathlib import Path

from benchmarks.local_vram_bench import recommended_num_ctx_for_vram
from benchmarks.public_eval_adapter import (
    grade_bfcl_task,
    grade_swebench_task,
    load_bfcl_mini_tasks,
    load_swebench_tasks,
)
from benchmarks.real_hermes_adapter import (
    build_hermes_command,
    build_hermes_config_yaml,
    compute_sha256_manifest,
    parse_hermes_usage,
    write_redacted_trajectory,
)
from harness.context.redactor import SecretRedactor


def test_real_hermes_default_vs_tuned_configs_and_commands() -> None:
    cfg_def = build_hermes_config_yaml(mode="default", model_id="qwen/qwen3-235b-a22b-2507")
    cfg_tuned = build_hermes_config_yaml(mode="tuned", model_id="qwen/qwen3-235b-a22b-2507")
    assert "prompt_caching: false" in cfg_def
    assert "prompt_caching: true" in cfg_tuned
    assert "browser" in cfg_tuned and "voice" in cfg_tuned

    cmd_def = build_hermes_command("hermes", prompt="hi", model_id="m", mode="default")
    cmd_tuned = build_hermes_command("hermes", prompt="hi", model_id="m", mode="tuned")
    assert "-t" not in cmd_def
    assert "-t" in cmd_tuned and "terminal,file" in cmd_tuned


def test_parse_hermes_usage_and_sha256_manifest(tmp_path: Path) -> None:
    sample = "prompt_tokens: 12,345\ncompletion_tokens=456\ncached_tokens: 1000\ncost: $0.00421"
    usage = parse_hermes_usage(sample)
    assert usage["prompt_tokens"] == 12345
    assert usage["completion_tokens"] == 456
    assert usage["cached_tokens"] == 1000
    assert abs(usage["cost_usd"] - 0.00421) < 1e-9

    redactor = SecretRedactor()
    redactor.register("top-secret-api-key")
    traj = write_redacted_trajectory(
        tmp_path / "traj.json",
        {"answer": "leaked top-secret-api-key"},
        redactor=redactor,
    )
    assert "top-secret-api-key" not in traj.read_text(encoding="utf-8")
    manifest = compute_sha256_manifest([traj])
    assert "traj.json" in manifest and len(manifest["traj.json"]) == 64


def test_recommended_num_ctx_for_vram() -> None:
    assert recommended_num_ctx_for_vram(8_192) == 8_192
    assert recommended_num_ctx_for_vram(12_227) == 16_384
    assert recommended_num_ctx_for_vram(24_576) == 32_768


def test_bfcl_mini_and_swebench_mini_graders(tmp_path: Path) -> None:
    bfcl = load_bfcl_mini_tasks()
    assert len(bfcl) >= 8
    t0 = bfcl[0]
    ws0 = tmp_path / "bfcl0"
    ws0.mkdir()
    (ws0 / t0["filename"]).write_text(t0["initial_code"], encoding="utf-8")
    assert grade_bfcl_task(ws0, t0, "42") is False
    (ws0 / t0["filename"]).write_text("def multiply(a, b): return a * b\n", encoding="utf-8")
    assert grade_bfcl_task(ws0, t0, "Result is 42") is True

    swe = load_swebench_tasks()
    assert len(swe) == 3
    s0 = swe[0]
    sws = tmp_path / "swe0"
    sws.mkdir()
    for fname, body in s0["files"].items():
        (sws / fname).write_text(body, encoding="utf-8")
    assert grade_swebench_task(sws, s0) is False
    (sws / "kv.py").write_text(
        s0["files"]["kv.py"].replace("split('=')", "split('=', 1)"),
        encoding="utf-8",
    )
    assert grade_swebench_task(sws, s0) is True
