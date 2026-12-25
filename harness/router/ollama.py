"""Local Ollama optional fallback client."""

from __future__ import annotations

import time
from typing import Any

import httpx

from harness.config.settings import HarnessConfig
from harness.router.models import ChatMessage, LLMResponse, ModelInfo
from harness.router.shim import ToolCallShim


class OllamaClient:
    """Async REST client for local Ollama (`GET /api/tags`, `POST /api/chat`)."""

    def __init__(self, config: HarnessConfig) -> None:
        self.config = config
        self._base = config.ollama_base_url.rstrip("/")

    async def list_local_models(self, client: httpx.AsyncClient | None = None) -> list[ModelInfo]:
        """Health-check local Ollama and return available models as ModelInfos."""
        owns = client is None
        http = client or httpx.AsyncClient(timeout=5.0)
        try:
            resp = await http.get(f"{self._base}/api/tags")
            if resp.status_code != 200:
                return []
            data = resp.json()
            models: list[ModelInfo] = []
            for entry in data.get("models", []):
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                models.append(
                    ModelInfo(
                        model_id=name,
                        name=f"{name} (local Ollama)",
                        provider="ollama",
                        context_length=int(self.config.ollama_num_ctx),
                        prompt_cost=0.0,
                        completion_cost=0.0,
                        request_cost=0.0,
                        image_cost=0.0,
                        supports_native_tools=False,
                        supports_reasoning=False,
                        speed_score=0.5,
                    )
                )
            return models
        except (httpx.HTTPError, ValueError):
            return []
        finally:
            if owns:
                await http.aclose()

    async def chat(
        self,
        model: ModelInfo,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        client: httpx.AsyncClient | None = None,
    ) -> LLMResponse:
        """Send a non-streaming chat completion request to local Ollama."""
        owns = client is None
        http = client or httpx.AsyncClient(timeout=self.config.http_timeout_sec)
        try:
            prepared = ToolCallShim.inject_shim_instructions(messages, tools) if tools else messages
            payload: dict[str, Any] = {
                "model": model.model_id,
                "messages": [m.to_api_dict() for m in prepared],
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "num_ctx": int(self.config.ollama_num_ctx),
                },
            }
            t0 = time.perf_counter()
            resp = await http.post(f"{self._base}/api/chat", json=payload)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message") or {}
            content = str(msg.get("content") or "")
            tool_calls = []
            used_shim = False
            if tools:
                content, tool_calls = ToolCallShim.parse_text_tool_calls(content)
                used_shim = bool(tool_calls)
            return LLMResponse(
                content=content,
                model_id=model.model_id,
                provider="ollama",
                cost_usd=0.0,
                tool_calls=tool_calls,
                prompt_tokens=int(data.get("prompt_eval_count") or 0),
                completion_tokens=int(data.get("eval_count") or 0),
                latency_ms=latency_ms,
                used_tool_shim=used_shim,
                finish_reason="tool_calls" if tool_calls else "stop",
                raw_provider_name="local-ollama",
            )
        finally:
            if owns:
                await http.aclose()
