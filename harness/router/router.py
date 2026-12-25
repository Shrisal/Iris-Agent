"""AdaptiveModelRouter — catalog discovery, billing firewall, pacing & Ollama failover."""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Callable
from typing import Any

import httpx

from harness.config.settings import HarnessConfig
from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor
from harness.router.catalog import CatalogDiscovery, CatalogReport
from harness.router.firewall import BillingFirewall, BillingFirewallError
from harness.router.models import ChatMessage, LLMResponse, ModelInfo, Role
from harness.router.ollama import OllamaClient
from harness.router.pacer import CooldownTracker, TokenBucketPacer
from harness.router.shim import ToolCallShim


class RouterExhaustedError(RuntimeError):
    """Raised when no OpenRouter model or local Ollama fallback succeeded."""


class AdaptiveModelRouter:
    """Routes LLM calls across qualifying OpenRouter models with retries & spend caps."""

    def __init__(
        self,
        config: HarnessConfig,
        api_key: str | None = None,
        redactor: SecretRedactor | None = None,
        ollama_client: OllamaClient | None = None,
        http_client: httpx.AsyncClient | None = None,
        spend_ledger: Any | None = None,
        task_id: str = "default",
        run_cap_usd: float | None = None,
        inflight_semaphore: asyncio.Semaphore | None = None,
        shared_pacer: TokenBucketPacer | None = None,
    ) -> None:
        self.config = config
        self.api_key = api_key
        self.redactor = redactor or DEFAULT_REDACTOR
        if api_key:
            self.redactor.register(api_key)
        self.firewall = BillingFirewall(config)
        self.catalog = CatalogDiscovery(config, self.firewall, api_key)
        self.pacer = TokenBucketPacer(config.requests_per_minute, config.burst_capacity)
        self._shared_pacer = shared_pacer
        self._inflight_semaphore = inflight_semaphore
        self.governor_wait_ms: float = 0.0
        self.cooldowns = CooldownTracker()
        self.ollama = ollama_client or OllamaClient(config)
        self._http = http_client
        self._shared_http: httpx.AsyncClient | None = None
        self.spend_ledger = spend_ledger
        self.task_id = task_id
        self.run_cap_usd = run_cap_usd
        self.last_notice: str | None = None
        self.total_failovers: int = 0
        self.total_ollama_fallbacks: int = 0
        self.total_retries: int = 0

    def _get_http_client(self) -> httpx.AsyncClient:
        """Return injected or persistent keep-alive AsyncClient for sticky KV caching."""
        if self._http is not None:
            return self._http
        if self._shared_http is None or self._shared_http.is_closed:
            self._shared_http = httpx.AsyncClient(
                timeout=self.config.http_timeout_sec,
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
            )
        return self._shared_http

    async def aclose(self) -> None:
        if self._shared_http is not None and not self._shared_http.is_closed:
            await self._shared_http.aclose()
            self._shared_http = None

    def seed_catalog(self, report: CatalogReport) -> None:
        """Inject a pre-built CatalogReport (useful for tests or cached startup)."""
        self.catalog._last_report = report

    async def refresh_catalog(self, force: bool = False) -> CatalogReport:
        """Discover live models from OpenRouter or disk cache if fresh."""
        if not force and not self.catalog.is_stale() and self.catalog.last_report is not None:
            return self.catalog.last_report
        if not force:
            cached = self.catalog.load_disk_cache()
            if cached is not None:
                return cached
        report = await self.catalog.discover(client=self._http)
        self.catalog.save_disk_cache(report)
        return report

    def get_candidates(self, role: Role) -> list[ModelInfo]:
        """Return ordered non-cooling-down OpenRouter candidates passing Lock 1.

        If `role_model_overrides[role.value]` or `config.preferred_model_id` is set,
        ONLY that pinned model is returned (still checked through Lock 1, 2, and 3).
        """
        report = self.catalog.last_report
        if report is None:
            return []
        pinned_id = self.config.role_model_overrides.get(role.value) or self.config.preferred_model_id
        if pinned_id:
            pinned = [
                m
                for m in report.qualifying_models
                if m.model_id == pinned_id
                and not self.cooldowns.is_cooling_down(m.model_id)
                and self.firewall.allows_model(m)
            ]
            return pinned
        shortlist = report.shortlists.get(role, report.qualifying_models)
        result: list[ModelInfo] = []
        for model in shortlist:
            if self.cooldowns.is_cooling_down(model.model_id):
                continue
            if self.firewall.allows_model(model):
                result.append(model)
        return result

    async def chat(
        self,
        role: Role,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        force_model: ModelInfo | None = None,
        use_pacer: bool = True,
        on_token: Callable[[str], None] | None = None,
        force_tool_shim: bool = False,
    ) -> LLMResponse:
        """Execute a chat completion through the billing firewall with failover."""
        self.last_notice = None

        # Scrub any accidental secret values from outbound messages before sending!
        safe_messages = [
            ChatMessage(
                role=m.role,
                content=self.redactor.redact_text(m.content),
                name=m.name,
                tool_call_id=m.tool_call_id,
                tool_calls=self.redactor.redact_obj(m.tool_calls) if m.tool_calls else None,
            )
            for m in messages
        ]

        if force_model is not None:
            # Explicit model still MUST pass all 3 firewall locks!
            self.firewall.check_registry_gate(force_model)
            candidates = [force_model]
        else:
            if self.api_key and self.catalog.last_report is None:
                try:
                    await self.refresh_catalog()
                except httpx.HTTPError as exc:
                    self.last_notice = f"OpenRouter catalog unreachable ({exc})."
            candidates = self.get_candidates(role)
            if not candidates and not self.config.enable_ollama_fallback:
                pinned_id = self.config.role_model_overrides.get(role.value) or self.config.preferred_model_id
                if pinned_id:
                    st = self.cooldowns.status().get(pinned_id)
                    if st is not None:
                        wait_s = min(6.0, max(0.0, float(st.get("remaining_sec", 0.0))))
                        if wait_s > 0.0:
                            await asyncio.sleep(wait_s)
                            self.governor_wait_ms += wait_s * 1000.0
                        self.cooldowns.clear(pinned_id)
                        candidates = self.get_candidates(role)

        errors: list[str] = []

        for idx, model in enumerate(candidates):
            try:
                if model.provider == "ollama":
                    return await self._dispatch_ollama(model, safe_messages, tools, max_tokens)
                resp = await self._dispatch_openrouter(
                    model=model,
                    role=role,
                    messages=safe_messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    use_pacer=use_pacer,
                    on_token=on_token,
                    force_tool_shim=force_tool_shim,
                )
                if idx > 0:
                    self.total_failovers += 1
                    self.last_notice = f"Rotated to backup model: {model.model_id}"
                return resp
            except BillingFirewallError:
                # Never silently swallow a billing/budget firewall violation!
                raise
            except _RetryableModelError as exc:
                self.cooldowns.mark_cooldown(model.model_id, exc.cooldown_sec, exc.reason)
                errors.append(f"{model.model_id}: {exc.reason}")
                continue

        # Fallback to local Ollama ONLY if explicitly enabled.
        if self.config.enable_ollama_fallback and force_model is None:
            local_models = await self.ollama.list_local_models(client=self._http)
            if local_models:
                chosen = next(
                    (m for m in local_models if m.model_id.startswith(self.config.ollama_default_model)),
                    local_models[0],
                )
                self.firewall.check_registry_gate(chosen)
                self.total_ollama_fallbacks += 1
                self.last_notice = f"Engaged local Ollama fallback: {chosen.model_id}"
                return await self._dispatch_ollama(chosen, safe_messages, tools, max_tokens)
            errors.append("ollama: no running local Ollama instance or models found")

        detail = "; ".join(errors) if errors else "no qualifying OpenRouter models available"
        raise RouterExhaustedError(f"All OpenRouter candidates exhausted for role={role.value}: {detail}")

    async def _dispatch_ollama(
        self,
        model: ModelInfo,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
    ) -> LLMResponse:
        # Lock 3 pre-flight check even for local fallback
        self.firewall.preflight_assert(model, {"model": model.model_id})
        return await self.ollama.chat(
            model=model,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            client=self._http,
        )

    async def _dispatch_openrouter(
        self,
        model: ModelInfo,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        use_pacer: bool,
        on_token: Callable[[str], None] | None = None,
        role: Role = Role.EXECUTOR,
        force_tool_shim: bool = False,
    ) -> LLMResponse:
        if not self.api_key:
            raise _RetryableModelError("Missing OpenRouter API key", cooldown_sec=self.config.policy_cooldown_sec)

        use_shim = bool(tools) and (force_tool_shim or not model.supports_native_tools)
        outbound_messages = (
            ToolCallShim.inject_shim_instructions(messages, tools) if use_shim and tools else messages
        )

        raw_payload: dict[str, Any] = {
            "model": model.model_id,
            "messages": [m.to_api_dict() for m in outbound_messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools and not use_shim:
            raw_payload["tools"] = tools
            raw_payload["tool_choice"] = "auto"
        # Suppress hidden chain-of-thought reasoning overhead strictly on true hybrid-reasoning models
        if role in (Role.EXECUTOR, Role.VERIFIER) and model.is_hybrid_reasoning:
            raw_payload["reasoning"] = {"enabled": False}

        # Lock 2: Enforce per-1M-token max_price provider routing constraints.
        payload = self.firewall.enforce_payload(raw_payload)

        # Lock 3: Pre-flight immutable assertion (cost, max_price, AND spend caps).
        soft_warn = self.firewall.preflight_assert(
            model,
            payload,
            spend_ledger=self.spend_ledger,
            task_id=self.task_id,
            run_cap_usd=self.run_cap_usd,
        )
        if soft_warn:
            self.last_notice = soft_warn

        if on_token is not None:
            return await self._stream_openrouter(
                http=http if (http := self._get_http_client()) else self._get_http_client(),
                url=f"{self.config.openrouter_base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://localhost/iris-agent",
                    "X-Title": "Iris Agent",
                },
                payload=payload,
                model=model,
                tools=tools,
                use_shim=use_shim,
                use_pacer=use_pacer,
                on_token=on_token,
            )

        url = f"{self.config.openrouter_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost/iris-agent",
            "X-Title": "Iris Agent",
        }

        max_attempts = 1 + max(0, int(self.config.max_retries))
        http = self._get_http_client()
        # Pace whenever a shared global governor pacer is attached.
        active_pacer = self._shared_pacer or self.pacer
        should_pace = use_pacer and (self._shared_pacer is not None)
        resp: httpx.Response | None = None
        latency_ms = 0.0
        last_err_reason = ""
        last_cooldown = self.config.error_cooldown_sec
        hard_wall_timeout = float(
            getattr(self.config, "hard_wall_timeout_sec", None)
            or max(45.0, float(self.config.http_timeout_sec) + 15.0)
        )
        for attempt in range(max_attempts):
            if should_pace:
                t_pace0 = time.perf_counter()
                await active_pacer.acquire(1.0)
                self.governor_wait_ms += (time.perf_counter() - t_pace0) * 1000.0
            try:
                if self._inflight_semaphore is not None:
                    t_sem0 = time.perf_counter()
                    async with self._inflight_semaphore:
                        self.governor_wait_ms += (time.perf_counter() - t_sem0) * 1000.0
                        t0 = time.perf_counter()
                        try:
                            resp = await asyncio.wait_for(
                                http.post(url, headers=headers, json=payload),
                                timeout=hard_wall_timeout,
                            )
                        except asyncio.TimeoutError as exc:
                            raise httpx.ReadTimeout("hard wall-clock HTTP timeout") from exc
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    t0 = time.perf_counter()
                    try:
                        resp = await asyncio.wait_for(
                            http.post(url, headers=headers, json=payload),
                            timeout=hard_wall_timeout,
                        )
                    except asyncio.TimeoutError as exc:
                        raise httpx.ReadTimeout("hard wall-clock HTTP timeout") from exc
                    latency_ms = (time.perf_counter() - t0) * 1000.0
            except httpx.HTTPError as exc:
                last_err_reason = f"network error: {exc}"
                last_cooldown = self.config.error_cooldown_sec
                if attempt + 1 < max_attempts:
                    await self._backoff_sleep(attempt)
                    continue
                raise _RetryableModelError(last_err_reason, cooldown_sec=last_cooldown) from exc

            if resp.status_code in (408, 409, 425, 429) or resp.status_code >= 500:
                last_cooldown = (
                    self.config.rate_limit_cooldown_sec
                    if resp.status_code == 429
                    else self.config.error_cooldown_sec
                )
                last_err_reason = (
                    "HTTP 429 rate limited"
                    if resp.status_code == 429
                    else f"HTTP {resp.status_code} provider overload"
                )
                if attempt + 1 < max_attempts:
                    retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                    await self._backoff_sleep(attempt, retry_after=retry_after)
                    continue
                raise _RetryableModelError(last_err_reason, cooldown_sec=last_cooldown)

            if (
                resp.status_code in (400, 422)
                and "reasoning" in payload
                and "reasoning" in resp.text.lower()
            ):
                payload = {k: v for k, v in payload.items() if k != "reasoning"}
                if attempt + 1 < max_attempts:
                    continue
            if resp.status_code >= 400:
                raise _RetryableModelError(
                    f"HTTP {resp.status_code}: {self.redactor.redact_text(resp.text[:240])}",
                    cooldown_sec=self.config.error_cooldown_sec,
                )
            try:
                data = resp.json()
            except ValueError as exc:
                last_err_reason = f"invalid JSON from upstream: {exc}"
                if attempt + 1 < max_attempts:
                    await self._backoff_sleep(attempt)
                    continue
                raise _RetryableModelError(last_err_reason, cooldown_sec=self.config.error_cooldown_sec) from exc
            choices = (data.get("choices") or []) if isinstance(data, dict) else []
            if not choices:
                err_obj = data.get("error") if isinstance(data, dict) else None
                err_blob = json.dumps(err_obj) if err_obj else resp.text[:240]
                last_err_reason = (
                    f"empty choices in response ({self.redactor.redact_text(err_blob[:160])})"
                    if err_obj
                    else "empty choices in response"
                )
                if attempt + 1 < max_attempts:
                    await self._backoff_sleep(attempt)
                    continue
                raise _RetryableModelError(last_err_reason, cooldown_sec=self.config.error_cooldown_sec)
            break

        assert resp is not None

        choice = choices[0]
        msg = choice.get("message") or {}
        finish_reason = str(choice.get("finish_reason") or "stop")
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        content = str(content)

        tool_calls = ToolCallShim.parse_native_tool_calls(msg.get("tool_calls"), finish_reason=finish_reason)
        used_shim_flag = use_shim
        if not tool_calls and tools and (
            "<tool_call>" in content.lower()
            or "```" in content
            or "<function=" in content.lower()
            or "<|python_tag|>" in content.lower()
            or ("{" in content and any(k in content for k in ('"arguments"', '"parameters"', '"args"')))
        ):
            allowed_names = {str((t.get("function") or t).get("name") or "") for t in tools}
            content, tool_calls = ToolCallShim.parse_text_tool_calls(content, allowed_names=allowed_names)
            used_shim_flag = True if tool_calls else used_shim_flag

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(prompt_details.get("cached_tokens") or 0)
        raw_cost = usage.get("cost")
        if raw_cost is not None and float(raw_cost) > 0.0:
            actual_cost = float(raw_cost)
        elif prompt_tokens or completion_tokens:
            actual_cost = (
                prompt_tokens * max(0.0, model.prompt_cost)
                + completion_tokens * max(0.0, model.completion_cost)
            )
        else:
            actual_cost = 0.0

        if self.spend_ledger is not None:
            self.spend_ledger.record(
                task_id=self.task_id,
                model_id=model.model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cost_usd=actual_cost,
            )

        return LLMResponse(
            content=content,
            model_id=model.model_id,
            provider="openrouter",
            cost_usd=actual_cost,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            latency_ms=latency_ms,
            used_tool_shim=used_shim_flag,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            raw_provider_name=data.get("provider"),
        )

    async def _stream_openrouter(
        self,
        *,
        http: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        model: ModelInfo,
        tools: list[dict[str, Any]] | None,
        use_shim: bool,
        use_pacer: bool,
        on_token: Callable[[str], None],
    ) -> LLMResponse:
        """SSE streaming variant preserving billing firewall & SpendLedger accounting."""
        stream_payload = dict(payload)
        stream_payload["stream"] = True
        stream_payload["stream_options"] = {"include_usage": True}

        active_pacer = self._shared_pacer or self.pacer
        if use_pacer and (self._shared_pacer is not None):
            t_p0 = time.perf_counter()
            await active_pacer.acquire(1.0)
            self.governor_wait_ms += (time.perf_counter() - t_p0) * 1000.0

        content_chunks: list[str] = []
        tc_acc: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        finish_reason = "stop"
        raw_provider_name: str | None = None
        t0 = time.perf_counter()

        async def _consume() -> None:
            nonlocal usage, finish_reason, raw_provider_name, stream_payload
            for attempt in range(2):
                async with http.stream("POST", url, headers=headers, json=stream_payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="ignore")
                        if (
                            attempt == 0
                            and resp.status_code in (400, 422)
                            and "reasoning" in stream_payload
                            and "reasoning" in body.lower()
                        ):
                            stream_payload = {k: v for k, v in stream_payload.items() if k != "reasoning"}
                            continue
                        raise _RetryableModelError(
                            f"HTTP {resp.status_code}: {self.redactor.redact_text(body[:240])}",
                            cooldown_sec=self.config.error_cooldown_sec,
                        )
                    async for line in resp.aiter_lines():
                        s = line.strip()
                        if not s or not s.startswith("data:"):
                            continue
                        data_str = s[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("provider"):
                            raw_provider_name = str(chunk["provider"])
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        ch0 = choices[0]
                        if ch0.get("finish_reason"):
                            finish_reason = str(ch0["finish_reason"])
                        delta = ch0.get("delta") or {}
                        txt = delta.get("content")
                        if txt:
                            content_chunks.append(txt)
                            on_token(txt)
                        for tc_delta in delta.get("tool_calls") or []:
                            t_idx = int(tc_delta.get("index", 0))
                            entry = tc_acc.setdefault(
                                t_idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                            )
                            if tc_delta.get("id"):
                                entry["id"] = tc_delta["id"]
                            fn_d = tc_delta.get("function") or {}
                            if fn_d.get("name"):
                                entry["function"]["name"] += fn_d["name"]
                            if fn_d.get("arguments"):
                                entry["function"]["arguments"] += fn_d["arguments"]
                    break

        hard_wall_timeout = float(
            getattr(self.config, "hard_wall_timeout_sec", None)
            or max(45.0, float(self.config.http_timeout_sec) + 15.0)
        )
        try:
            if self._inflight_semaphore is not None:
                t_s0 = time.perf_counter()
                async with self._inflight_semaphore:
                    self.governor_wait_ms += (time.perf_counter() - t_s0) * 1000.0
                    try:
                        await asyncio.wait_for(_consume(), timeout=hard_wall_timeout)
                    except asyncio.TimeoutError as exc:
                        raise httpx.ReadTimeout("hard wall-clock HTTP timeout") from exc
            else:
                try:
                    await asyncio.wait_for(_consume(), timeout=hard_wall_timeout)
                except asyncio.TimeoutError as exc:
                    raise httpx.ReadTimeout("hard wall-clock HTTP timeout") from exc
        except httpx.HTTPError as exc:
            raise _RetryableModelError(
                f"network error: {exc}",
                cooldown_sec=self.config.error_cooldown_sec,
            ) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = "".join(content_chunks)
        raw_tcs = [tc_acc[k] for k in sorted(tc_acc)] if tc_acc else None
        tool_calls = ToolCallShim.parse_native_tool_calls(raw_tcs, finish_reason=finish_reason)
        used_shim_flag = use_shim
        if not tool_calls and tools and (
            "<tool_call>" in content.lower()
            or "```" in content
            or "<function=" in content.lower()
            or "<|python_tag|>" in content.lower()
            or ("{" in content and any(k in content for k in ('"arguments"', '"parameters"', '"args"')))
        ):
            allowed_names = {str((t.get("function") or t).get("name") or "") for t in tools}
            content, tool_calls = ToolCallShim.parse_text_tool_calls(content, allowed_names=allowed_names)
            used_shim_flag = True if tool_calls else used_shim_flag

        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(prompt_details.get("cached_tokens") or 0)
        raw_cost = usage.get("cost")
        if raw_cost is not None and float(raw_cost) > 0.0:
            actual_cost = float(raw_cost)
        elif prompt_tokens or completion_tokens:
            actual_cost = (
                prompt_tokens * max(0.0, model.prompt_cost)
                + completion_tokens * max(0.0, model.completion_cost)
            )
        else:
            actual_cost = 0.0

        if self.spend_ledger is not None:
            self.spend_ledger.record(
                task_id=self.task_id,
                model_id=model.model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cost_usd=actual_cost,
            )

        return LLMResponse(
            content=content,
            model_id=model.model_id,
            provider="openrouter",
            cost_usd=actual_cost,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            latency_ms=latency_ms,
            used_tool_shim=used_shim_flag,
            finish_reason=finish_reason,
            raw_provider_name=raw_provider_name,
        )

    async def _backoff_sleep(self, attempt: int, retry_after: float | None = None) -> None:
        self.total_retries += 1
        schedule = self.config.retry_backoff_secs or (3.0, 8.0, 18.0)
        base_delay = schedule[min(attempt, len(schedule) - 1)]
        jitter = random.uniform(0.0, min(0.5, base_delay * 0.1)) if base_delay > 0 else 0.0
        delay = max(base_delay + jitter, retry_after or 0.0)
        if delay > 0:
            await asyncio.sleep(delay)


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    try:
        val = float(header_val.strip())
        return max(0.0, min(val, 60.0))
    except ValueError:
        return None


class _RetryableModelError(Exception):
    def __init__(self, reason: str, cooldown_sec: float = 30.0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.cooldown_sec = cooldown_sec
