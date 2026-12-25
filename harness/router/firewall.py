"""Price-Ceiling & Spend-Ledger Billing Firewall.

Unit Conversion Rule (OpenRouter API):
  - Catalog endpoints (`/models/user`, `/models`) report pricing in **USD per token**.
  - Chat completion request `provider.max_price` expects **USD per 1,000,000 tokens**.

Every outbound OpenRouter request must pass three independent checks:
- Lock 1 (Registry Gate): Reject models above configured price ceilings at catalog ingestion.
- Lock 2 (Payload Enforcement): Inject `provider.max_price` in per-1M-token USD units.
- Lock 3 (Pre-Flight Assertion): Immutable guard verifying unit-normalized model cost,
  payload `max_price` fields, and active SpendLedger circuit breakers before dispatch.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from harness.config.settings import HarnessConfig
from harness.router.models import ModelInfo

_PER_MILLION = 1_000_000.0


class BillingFirewallError(RuntimeError):
    """Raised whenever any lock or budget circuit breaker of the Billing Firewall trips."""

    def __init__(self, lock: str, reason: str, model_id: str = "") -> None:
        self.lock = lock
        self.reason = reason
        self.model_id = model_id
        prefix = f"[FIREWALL {lock}]"
        if model_id:
            super().__init__(f"{prefix} Blocked '{model_id}': {reason}")
        else:
            super().__init__(f"{prefix} {reason}")


def _max_price_per_million_dict(config: HarnessConfig) -> dict[str, int | float]:
    """Return `provider.max_price` in OpenRouter's per-1M-token USD units."""
    return {
        "prompt": float(config.max_input_price_per_million),
        "completion": float(config.max_output_price_per_million),
        "request": float(config.max_request_fee),
        "image": float(config.max_image_fee),
    }


def _model_within_price_ceiling(model: ModelInfo, config: HarnessConfig) -> tuple[bool, str]:
    """Compare per-token `ModelInfo` costs against configured ceilings."""
    if (
        model.prompt_cost < 0
        or model.completion_cost < 0
        or model.request_cost < 0
        or model.image_cost < 0
    ):
        return False, "Unknown/negative pricing rejected."

    max_prompt_per_tok = config.max_input_price_per_million / _PER_MILLION
    max_comp_per_tok = config.max_output_price_per_million / _PER_MILLION
    eps = 1e-12
    if model.prompt_cost > max_prompt_per_tok + eps:
        return False, (
            f"Input price ${model.prompt_cost * _PER_MILLION:.4f}/1M exceeds "
            f"ceiling ${config.max_input_price_per_million:.4f}/1M."
        )
    if model.completion_cost > max_comp_per_tok + eps:
        return False, (
            f"Output price ${model.completion_cost * _PER_MILLION:.4f}/1M exceeds "
            f"ceiling ${config.max_output_price_per_million:.4f}/1M."
        )
    if model.request_cost > config.max_request_fee + eps:
        return False, f"Request fee ${model.request_cost:.6f} exceeds ceiling ${config.max_request_fee:.6f}."
    if model.image_cost > config.max_image_fee + eps:
        return False, f"Image fee ${model.image_cost:.6f} exceeds ceiling ${config.max_image_fee:.6f}."
    return True, ""


class BillingFirewall:
    """Enforces configurable price ceilings and spend caps across three checks."""

    def __init__(self, config: HarnessConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # Lock 1: Registry Gate (at catalog ingestion)
    # ------------------------------------------------------------------
    def check_registry_gate(self, model: ModelInfo) -> None:
        """Raise BillingFirewallError if a model violates pricing policy."""
        if model.provider != "openrouter":
            if (
                model.prompt_cost < 0
                or model.completion_cost < 0
                or model.request_cost < 0
                or model.image_cost < 0
            ):
                raise BillingFirewallError("LOCK-1", "Unknown/negative pricing rejected.", model.model_id)
            return

        ok, reason = _model_within_price_ceiling(model, self.config)
        if not ok:
            raise BillingFirewallError("LOCK-1", reason, model.model_id)

    def allows_model(self, model: ModelInfo) -> bool:
        """Non-raising boolean wrapper around Lock 1."""
        try:
            self.check_registry_gate(model)
            return True
        except BillingFirewallError:
            return False

    # ------------------------------------------------------------------
    # Lock 2: Payload Enforcement (outbound request mutation)
    # ------------------------------------------------------------------
    def enforce_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of payload with per-1M-token `max_price` constraints."""
        enforced = deepcopy(payload)
        provider_cfg = dict(enforced.get("provider") or {})

        if self.config.provider_sort:
            provider_cfg["sort"] = self.config.provider_sort

        provider_cfg["max_price"] = _max_price_per_million_dict(self.config)
        enforced["provider"] = provider_cfg
        return enforced

    # ------------------------------------------------------------------
    # Lock 3: Pre-Flight Assertion (immediately before bytes leave host)
    # ------------------------------------------------------------------
    def preflight_assert(
        self,
        model: ModelInfo,
        payload: dict[str, Any],
        *,
        spend_ledger: Any | None = None,
        task_id: str | None = None,
        run_cap_usd: float | None = None,
    ) -> str | None:
        """Final immutable check on resolved model cost, payload guards, and spend caps."""
        if model.provider != "openrouter":
            payload_model = str(payload.get("model") or "")
            if payload_model != model.model_id:
                raise BillingFirewallError(
                    "LOCK-3",
                    f"Payload model '{payload_model}' does not match verified model '{model.model_id}'.",
                    model.model_id,
                )
            if model.provider != "ollama" and spend_ledger is not None:
                return spend_ledger.check_budget(
                    self.config,
                    task_id=task_id,
                    run_cap_usd=run_cap_usd,
                )
            return None

        payload_model = str(payload.get("model") or "")
        if payload_model != model.model_id:
            raise BillingFirewallError(
                "LOCK-3",
                f"Payload model '{payload_model}' does not match verified model '{model.model_id}'.",
                model.model_id,
            )

        ok, reason = _model_within_price_ceiling(model, self.config)
        if not ok:
            raise BillingFirewallError("LOCK-3", f"Aborted dispatch: {reason}", model.model_id)

        provider_cfg = payload.get("provider")
        if not isinstance(provider_cfg, dict):
            raise BillingFirewallError(
                "LOCK-3",
                "Aborted dispatch: missing provider routing guard in payload.",
                model.model_id,
            )
        max_price = provider_cfg.get("max_price")
        if not isinstance(max_price, dict):
            raise BillingFirewallError(
                "LOCK-3",
                "Aborted dispatch: missing provider.max_price in payload.",
                model.model_id,
            )

        expected_limits = _max_price_per_million_dict(self.config)
        for field_name, limit_val in expected_limits.items():
            val = max_price.get(field_name)
            if val is None or float(val) > float(limit_val) + 1e-12:
                raise BillingFirewallError(
                    "LOCK-3",
                    f"Aborted dispatch: provider.max_price.{field_name}={val!r} exceeds ceiling {limit_val}.",
                    model.model_id,
                )

        if spend_ledger is not None:
            return spend_ledger.check_budget(
                self.config,
                task_id=task_id,
                run_cap_usd=run_cap_usd,
            )
        return None
