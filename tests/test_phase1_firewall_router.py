"""Phase 1 verification: env loader, SecretRedactor, BillingFirewall, Catalog & Ollama failover."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from harness.config.env_loader import load_api_key
from harness.config.settings import HarnessConfig
from harness.context.redactor import SecretRedactor
from harness.router.catalog import CatalogDiscovery
from harness.router.firewall import BillingFirewall, BillingFirewallError
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, Role
from harness.router.ollama import OllamaClient
from harness.router.router import AdaptiveModelRouter


def _budget_model(model_id: str = "meta/test-model", native_tools: bool = True) -> ModelInfo:
    return ModelInfo(
        model_id=model_id,
        name=model_id,
        provider="openrouter",
        context_length=32768,
        prompt_cost=0.10 / 1_000_000,
        completion_cost=0.50 / 1_000_000,
        request_cost=0.0,
        image_cost=0.0,
        supports_native_tools=native_tools,
    )


def test_env_loader_and_redactor(tmp_path: Path) -> None:
    envs_dir = tmp_path / "ENVs"
    envs_dir.mkdir()
    fake_secret = "sk-or-v1-TESTSECRET1234567890ABCDEF"
    (envs_dir / ".env.txt").write_text(f"API_KEY={fake_secret}\n", encoding="utf-8")

    redactor = SecretRedactor()
    key, source = load_api_key(workspace_dir=tmp_path, redactor=redactor)
    assert key == fake_secret
    assert source is not None and "API_KEY" in source
    assert fake_secret not in source

    scrubbed = redactor.redact_text(f"Authorization: Bearer {fake_secret} leaked")
    assert fake_secret not in scrubbed
    assert "[REDACTED_SECRET]" in scrubbed
    assert not redactor.contains_secret(scrubbed)


def test_firewall_blocks_over_ceiling_and_tampered_payload() -> None:
    cfg = HarnessConfig(max_input_price_per_million=0.40, max_output_price_per_million=1.20)
    fw = BillingFirewall(cfg)

    expensive = ModelInfo(
        model_id="openai/gpt-4o",
        name="GPT-4o",
        prompt_cost=0.000005,
        completion_cost=0.000015,
        request_cost=0.0,
        image_cost=0.0,
    )
    unknown_cost = ModelInfo(
        model_id="mystery/unknown",
        name="Unknown Cost",
        prompt_cost=-1.0,
        completion_cost=0.0,
        request_cost=0.0,
        image_cost=0.0,
    )
    valid = _budget_model()

    # Lock 1
    with pytest.raises(BillingFirewallError) as exc1:
        fw.check_registry_gate(expensive)
    assert exc1.value.lock == "LOCK-1"

    with pytest.raises(BillingFirewallError):
        fw.check_registry_gate(unknown_cost)

    fw.check_registry_gate(valid)  # Should pass

    # Lock 2
    payload = fw.enforce_payload({"model": valid.model_id, "messages": []})
    assert payload["provider"]["max_price"] == {
        "prompt": 0.40,
        "completion": 1.20,
        "request": 0.0,
        "image": 0.0,
    }

    # Lock 3
    fw.preflight_assert(valid, payload)  # Should pass

    tampered_price = dict(payload)
    tampered_price["provider"] = {
        "max_price": {"prompt": 0.50, "completion": 1.20, "request": 0.0, "image": 0.0},
    }
    with pytest.raises(BillingFirewallError) as exc4:
        fw.preflight_assert(valid, tampered_price)
    assert exc4.value.lock == "LOCK-3"

    with pytest.raises(BillingFirewallError):
        fw.preflight_assert(expensive, {"model": expensive.model_id, "provider": payload["provider"]})


def test_catalog_filters_by_price_ceiling() -> None:
    cfg = HarnessConfig(max_input_price_per_million=0.40, max_output_price_per_million=1.20)
    fw = BillingFirewall(cfg)
    cat = CatalogDiscovery(cfg, fw, api_key="test-key")

    user_models = [
        {
            "id": "org/over-ceiling",
            "name": "Over Ceiling",
            "context_length": 64000,
            "pricing": {"prompt": "0.0001", "completion": "0.0002", "request": "0", "image": "0"},
            "supported_parameters": ["tools"],
        },
        {
            "id": "org/affordable",
            "name": "Affordable",
            "context_length": 32000,
            "pricing": {"prompt": "0.0000001", "completion": "0.0000005", "request": "0", "image": "0"},
            "supported_parameters": ["tools"],
        },
    ]
    report = cat.build_report_from_payloads(user_models)
    assert report.total_user_models == 2
    assert report.rejected_over_ceiling == 1
    assert [m.model_id for m in report.qualifying_models] == ["org/affordable"]
    assert report.shortlists[Role.EXECUTOR][0].supports_native_tools is True


def test_router_cooldown_rotation_and_ollama_fallback() -> None:
    cfg = HarnessConfig(
        max_input_price_per_million=0.40,
        max_output_price_per_million=1.20,
        enable_ollama_fallback=True,
        max_retries=0,
    )
    fw = BillingFirewall(cfg)
    cat = CatalogDiscovery(cfg, fw, api_key="sk-or-v1-dummykeydummykeydummykey00")
    report = cat.build_report_from_payloads(
        [
            {
                "id": "m/first",
                "context_length": 32000,
                "pricing": {"prompt": "0.0000001", "completion": "0.0000005", "request": "0", "image": "0"},
                "supported_parameters": ["tools"],
            },
            {
                "id": "m/second",
                "context_length": 32000,
                "pricing": {"prompt": "0.0000001", "completion": "0.0000005", "request": "0", "image": "0"},
                "supported_parameters": ["tools"],
            },
        ]
    )

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        # Verify Lock 2 payload on EVERY outbound OpenRouter request
        assert body["provider"]["max_price"]["prompt"] == 0.40
        calls.append(body["model"])
        if body["model"] == "m/first":
            return httpx.Response(429, text="rate limited")
        if body["model"] == "m/second":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "hello from second"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "cost": 0.0000032},
                },
            )
        return httpx.Response(500)

    class FakeOllama(OllamaClient):
        async def list_local_models(self, client=None):
            return [
                ModelInfo(
                    model_id="llama3.2",
                    name="llama3.2",
                    provider="ollama",
                    prompt_cost=0.0,
                    completion_cost=0.0,
                    request_cost=0.0,
                    image_cost=0.0,
                )
            ]

        async def chat(self, model, messages, tools=None, max_tokens=1024, client=None):
            return LLMResponse(
                content="hello from local ollama",
                model_id=model.model_id,
                provider="ollama",
                cost_usd=0.0,
            )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            router = AdaptiveModelRouter(
                cfg,
                api_key="sk-or-v1-dummykeydummykeydummykey00",
                ollama_client=FakeOllama(cfg),
                http_client=client,
            )
            router.seed_catalog(report)

            # First call hits 429 on first model -> rotates to second model!
            resp = await router.chat(
                Role.EXECUTOR, [ChatMessage(role="user", content="hi")], use_pacer=False
            )
            assert resp.model_id == "m/second"
            assert resp.content == "hello from second"
            assert calls == ["m/first", "m/second"]
            assert router.cooldowns.is_cooling_down("m/first")

            # Mark second on cooldown too -> falls back cleanly to local Ollama!
            router.cooldowns.mark_cooldown("m/second", 60.0, "simulated")
            resp2 = await router.chat(
                Role.EXECUTOR, [ChatMessage(role="user", content="hi again")], use_pacer=False
            )
            assert resp2.provider == "ollama"
            assert resp2.content == "hello from local ollama"
            assert router.total_ollama_fallbacks == 1

    asyncio.run(_run())
