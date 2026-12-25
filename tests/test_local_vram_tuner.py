"""Unit tests for Phase 4.2: Hardware-aware local VRAM auto-tuner & smart `num_ctx`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from harness.config.manager import ConfigManager
from harness.config.settings import HarnessConfig
from harness.router.local_tuner import (
    HardwareProfile,
    apply_tuning_to_config,
    compute_local_tuning,
    format_doctor_hardware_report,
)
from harness.router.models import ChatMessage, ModelInfo
from harness.router.ollama import OllamaClient
from harness.router.providers import get_provider


def test_compute_local_tuning_tiers() -> None:
    ctx8, fold8, m8 = compute_local_tuning(8_192)
    assert ctx8 == 8_192 and fold8 == 4_096 and m8

    ctx12, fold12, m12 = compute_local_tuning(12_227)
    assert ctx12 == 16_384 and fold12 == 8_192 and "qwen2.5-coder:7b" in m12

    ctx24, fold24, m24 = compute_local_tuning(24_576)
    assert ctx24 == 32_768 and fold24 == 14_000 and m24


def test_apply_tuning_and_doctor_report(tmp_path: Path) -> None:
    cm = ConfigManager(iris_home=tmp_path / ".iris")
    profile = HardwareProfile(
        os_name="Linux",
        hardware_tier="workstation",
        gpu_name="Workstation GPU",
        gpu_vendor="nvidia",
        vram_total_mb=16_384,
        vram_free_mb=15_500,
        ram_total_mb=32_768,
        recommended_num_ctx=16_384,
        recommended_fold_threshold=8_192,
        recommended_models=["qwen2.5-coder:7b"],
        local_servers=[{"provider": "ollama", "label": "Ollama", "online": False, "models": []}],
    )
    applied = apply_tuning_to_config(cm, profile)
    assert applied["providers.ollama.num_ctx"] == 16_384
    cfg = cm.apply_to_harness_config(HarnessConfig(workspace_dir=tmp_path))
    assert cfg.ollama_num_ctx == 16_384
    assert cfg.fold_threshold_tokens == 8_192

    report = format_doctor_hardware_report(profile)
    assert "Workstation GPU" in report and "16384" in report and "workstation" in report


def test_ollama_client_passes_configured_num_ctx(tmp_path: Path) -> None:
    captured: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"message": {"content": "ok"}, "prompt_eval_count": 10, "eval_count": 2},
        )

    cfg = HarnessConfig(workspace_dir=tmp_path, ollama_num_ctx=16_384)
    client = OllamaClient(cfg)
    model = ModelInfo(
        model_id="qwen2.5-coder:7b",
        name="qwen",
        provider="ollama",
        prompt_cost=0.0,
        completion_cost=0.0,
        request_cost=0.0,
        image_cost=0.0,
    )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await client.chat(model, [ChatMessage(role="user", content="hi")], client=http)

    asyncio.run(_run())
    assert captured and captured[0]["options"]["num_ctx"] == 16_384


def test_first_class_local_providers() -> None:
    lc = get_provider("llamacpp")
    vl = get_provider("vllm")
    assert lc is not None and lc.id == "llamacpp"
    assert vl is not None and vl.id == "vllm"
