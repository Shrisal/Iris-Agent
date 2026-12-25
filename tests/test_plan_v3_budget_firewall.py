"""Budget firewall verification: price ceiling, unit conversion, SpendLedger caps & retry backoff."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from harness.config.settings import HarnessConfig
from harness.router.catalog import CatalogDiscovery
from harness.router.firewall import BillingFirewall, BillingFirewallError
from harness.router.models import ChatMessage, ModelInfo, Role
from harness.router.router import AdaptiveModelRouter
from harness.telemetry.spend_ledger import SpendLedger


def test_unit_conversion_lock1_lock2_lock3() -> None:
    cfg = HarnessConfig(
        max_input_price_per_million=0.40,
        max_output_price_per_million=1.20,
    )
    fw = BillingFirewall(cfg)

    # $0.14 / 1M in, $0.70 / 1M out -> MUST PASS
    good = ModelInfo(
        model_id="qwen/qwen3-235b-a22b-2507",
        name="Qwen3 235B Instruct",
        prompt_cost=0.14 / 1_000_000,
        completion_cost=0.70 / 1_000_000,
        request_cost=0.0,
        image_cost=0.0,
    )
    # $15.00 / 1M in, $75.00 / 1M out -> MUST FAIL Lock 1 & Lock 3
    expensive = ModelInfo(
        model_id="anthropic/expensive-model",
        name="Expensive",
        prompt_cost=15.0 / 1_000_000,
        completion_cost=75.0 / 1_000_000,
        request_cost=0.0,
        image_cost=0.0,
    )

    fw.check_registry_gate(good)
    with pytest.raises(BillingFirewallError) as exc1:
        fw.check_registry_gate(expensive)
    assert exc1.value.lock == "LOCK-1"

    # Lock 2 expresses max_price in USD per 1,000,000 tokens
    payload = fw.enforce_payload({"model": good.model_id, "messages": []})
    assert payload["provider"]["max_price"] == {
        "prompt": 0.40,
        "completion": 1.20,
        "request": 0.0,
        "image": 0.0,
    }

    # Lock 3 accepts good + valid payload, blocks expensive and tampered payload
    fw.preflight_assert(good, payload)
    with pytest.raises(BillingFirewallError) as exc3:
        fw.preflight_assert(expensive, {"model": expensive.model_id, "provider": payload["provider"]})
    assert exc3.value.lock == "LOCK-3"

    tampered = dict(payload)
    tampered["provider"] = {
        "max_price": {"prompt": 0.50, "completion": 1.20, "request": 0.0, "image": 0.0},
    }
    with pytest.raises(BillingFirewallError):
        fw.preflight_assert(good, tampered)


def test_catalog_accepts_model_within_price_ceiling() -> None:
    cfg = HarnessConfig(
        max_input_price_per_million=0.40,
        max_output_price_per_million=1.20,
    )
    fw = BillingFirewall(cfg)
    cat = CatalogDiscovery(cfg, fw, api_key="test-key")

    user_models = [
        {
            "id": "qwen/qwen3-235b-a22b-2507",
            "name": "Qwen3 235B 2507",
            "context_length": 262144,
            "pricing": {"prompt": "0.00000010", "completion": "0.00000055"},
            "supported_parameters": ["tools"],
        }
    ]
    report = cat.build_report_from_payloads(user_models)
    assert len(report.qualifying_models) == 1
    chosen = report.qualifying_models[0]
    assert abs(chosen.prompt_cost * 1_000_000 - 0.10) < 1e-6
    assert abs(chosen.completion_cost * 1_000_000 - 0.55) < 1e-6


def test_spend_ledger_circuit_breakers(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        single_task_cap_usd=0.05,
        daily_cap_usd=0.25,
        monthly_soft_warn_usd=0.75,
        monthly_hard_cap_usd=1.20,
        benchmark_run_cap_usd=0.15,
    )
    ledger = SpendLedger(tmp_path / "spend.db")

    # Under budget -> OK
    ledger.record(task_id="task_a", model_id="m", prompt_tokens=1000, completion_tokens=500, cost_usd=0.02)
    assert ledger.check_budget(cfg, task_id="task_a", run_cap_usd=0.15) is None

    # Hit single-task cap ($0.05)
    ledger.record(task_id="task_a", model_id="m", prompt_tokens=1000, completion_tokens=500, cost_usd=0.03)
    with pytest.raises(BillingFirewallError) as exc_task:
        ledger.check_budget(cfg, task_id="task_a")
    assert exc_task.value.lock == "BUDGET"

    # Different task under benchmark cap works until $0.15
    ledger.record(task_id="task_b", model_id="m", prompt_tokens=1000, completion_tokens=500, cost_usd=0.10)
    with pytest.raises(BillingFirewallError) as exc_run:
        ledger.check_budget(cfg, task_id="task_c", run_cap_usd=0.15)
    assert exc_run.value.lock == "BUDGET"

    # Hit daily cap ($0.25)
    ledger.record(task_id="task_d", model_id="m", prompt_tokens=1000, completion_tokens=500, cost_usd=0.12)
    with pytest.raises(BillingFirewallError) as exc_day:
        ledger.check_budget(cfg, task_id="task_e")
    assert exc_day.value.lock == "BUDGET"
    ledger.close()


def test_in_place_retry_backoff_and_no_ollama_noise(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        enable_ollama_fallback=False,
        max_retries=3,
        retry_backoff_secs=(0.0, 0.0, 0.0),
        max_input_price_per_million=0.40,
        max_output_price_per_million=1.20,
    )
    ledger = SpendLedger(tmp_path / "spend.db")
    model = ModelInfo(
        model_id="qwen/qwen3-235b-a22b-2507",
        name="Qwen3 235B 2507",
        prompt_cost=0.10 / 1_000_000,
        completion_cost=0.55 / 1_000_000,
        request_cost=0.0,
        image_cost=0.0,
        supports_native_tools=True,
    )

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(502, text="temporary overload")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "recovered on attempt 3"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.0000375},
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            router = AdaptiveModelRouter(
                cfg,
                api_key="sk-or-v1-dummykeydummykeydummykey00",
                http_client=client,
                spend_ledger=ledger,
                task_id="retry_test",
            )
            resp = await router.chat(
                Role.EXECUTOR,
                [ChatMessage(role="user", content="ping")],
                force_model=model,
                use_pacer=False,
            )
            assert attempts == 3
            assert router.total_retries == 2
            assert resp.content == "recovered on attempt 3"
            assert abs(ledger.task_spend("retry_test") - 0.0000375) < 1e-9

    asyncio.run(_run())
    ledger.close()
