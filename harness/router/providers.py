"""Unified multi-provider registry and clean-room Anthropic Messages API translator.

Supports 28 LLM providers (OpenRouter, OpenAI, Anthropic, Google Gemini, DeepSeek,
xAI/Grok, Groq, Mistral, Together, Fireworks, Cerebras, NVIDIA NIM, Nous,
HuggingFace, Alibaba/Qwen, Z.AI/GLM, Kimi/Moonshot, MiniMax, Perplexity, Novita,
Nebius, StepFun, Upstage, Arcee, Vercel AI Gateway, Ollama, LM Studio, Custom/vLLM)
with Hermes-compatible aliases and `<provider>:<model>` routing syntax.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from harness.router.models import ChatMessage, ToolCall


@dataclass(frozen=True)
class ProviderDef:
    """Static descriptor for a supported LLM provider."""

    id: str
    name: str
    transport: str  # "openai_chat" | "anthropic_messages" | "ollama_native"
    base_url: str
    api_key_env_vars: tuple[str, ...]
    base_url_env_var: str = ""
    default_model: str = ""
    aliases: tuple[str, ...] = ()
    auth_type: str = "api_key"  # "api_key" | "optional_key" | "none"
    is_aggregator: bool = False


PROVIDERS: tuple[ProviderDef, ...] = (
    ProviderDef(
        id="openrouter",
        name="OpenRouter",
        transport="openai_chat",
        base_url="https://openrouter.ai/api/v1",
        api_key_env_vars=("OPENROUTER_API_KEY", "API_KEY"),
        base_url_env_var="OPENROUTER_BASE_URL",
        default_model="auto",
        is_aggregator=True,
    ),
    ProviderDef(
        id="openai",
        name="OpenAI",
        transport="openai_chat",
        base_url="https://api.openai.com/v1",
        api_key_env_vars=("OPENAI_API_KEY",),
        base_url_env_var="OPENAI_BASE_URL",
        default_model="gpt-4.1-mini",
        aliases=("openai-api",),
    ),
    ProviderDef(
        id="anthropic",
        name="Anthropic",
        transport="anthropic_messages",
        base_url="https://api.anthropic.com",
        api_key_env_vars=("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN"),
        base_url_env_var="ANTHROPIC_BASE_URL",
        default_model="claude-sonnet-4-5",
        aliases=("claude", "claude-code"),
    ),
    ProviderDef(
        id="google",
        name="Google Gemini",
        transport="openai_chat",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        base_url_env_var="GEMINI_BASE_URL",
        default_model="gemini-2.5-flash",
        aliases=("gemini",),
    ),
    ProviderDef(
        id="deepseek",
        name="DeepSeek",
        transport="openai_chat",
        base_url="https://api.deepseek.com/v1",
        api_key_env_vars=("DEEPSEEK_API_KEY",),
        base_url_env_var="DEEPSEEK_BASE_URL",
        default_model="deepseek-chat",
        aliases=("deep-seek",),
    ),
    ProviderDef(
        id="xai",
        name="xAI (Grok)",
        transport="openai_chat",
        base_url="https://api.x.ai/v1",
        api_key_env_vars=("XAI_API_KEY",),
        base_url_env_var="XAI_BASE_URL",
        default_model="grok-3-mini",
        aliases=("grok", "x-ai", "x.ai"),
    ),
    ProviderDef(
        id="groq",
        name="Groq",
        transport="openai_chat",
        base_url="https://api.groq.com/openai/v1",
        api_key_env_vars=("GROQ_API_KEY",),
        base_url_env_var="GROQ_BASE_URL",
        default_model="llama-3.3-70b-versatile",
    ),
    ProviderDef(
        id="mistral",
        name="Mistral AI",
        transport="openai_chat",
        base_url="https://api.mistral.ai/v1",
        api_key_env_vars=("MISTRAL_API_KEY",),
        base_url_env_var="MISTRAL_BASE_URL",
        default_model="mistral-small-latest",
    ),
    ProviderDef(
        id="together",
        name="Together AI",
        transport="openai_chat",
        base_url="https://api.together.xyz/v1",
        api_key_env_vars=("TOGETHER_API_KEY",),
        base_url_env_var="TOGETHER_BASE_URL",
        default_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        is_aggregator=True,
    ),
    ProviderDef(
        id="fireworks",
        name="Fireworks AI",
        transport="openai_chat",
        base_url="https://api.fireworks.ai/inference/v1",
        api_key_env_vars=("FIREWORKS_API_KEY",),
        base_url_env_var="FIREWORKS_BASE_URL",
        default_model="accounts/fireworks/models/llama-v3p3-70b-instruct",
        aliases=("fireworks-ai", "fw"),
        is_aggregator=True,
    ),
    ProviderDef(
        id="cerebras",
        name="Cerebras",
        transport="openai_chat",
        base_url="https://api.cerebras.ai/v1",
        api_key_env_vars=("CEREBRAS_API_KEY",),
        base_url_env_var="CEREBRAS_BASE_URL",
        default_model="llama-3.3-70b",
    ),
    ProviderDef(
        id="nvidia",
        name="NVIDIA NIM",
        transport="openai_chat",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_env_vars=("NVIDIA_API_KEY",),
        base_url_env_var="NVIDIA_BASE_URL",
        default_model="meta/llama-3.3-70b-instruct",
        aliases=("nim", "nvidia-nim", "nemotron"),
        is_aggregator=True,
    ),
    ProviderDef(
        id="nous",
        name="Nous Portal",
        transport="openai_chat",
        base_url="https://inference-api.nousresearch.com/v1",
        api_key_env_vars=("NOUS_API_KEY",),
        base_url_env_var="NOUS_BASE_URL",
        default_model="Hermes-3-Llama-3.1-70B",
    ),
    ProviderDef(
        id="huggingface",
        name="Hugging Face",
        transport="openai_chat",
        base_url="https://router.huggingface.co/v1",
        api_key_env_vars=("HF_TOKEN", "HUGGINGFACE_API_KEY"),
        base_url_env_var="HF_BASE_URL",
        default_model="meta-llama/Llama-3.3-70B-Instruct",
        aliases=("hf", "hugging-face"),
        is_aggregator=True,
    ),
    ProviderDef(
        id="alibaba",
        name="Alibaba Cloud (Qwen)",
        transport="openai_chat",
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        api_key_env_vars=("DASHSCOPE_API_KEY",),
        base_url_env_var="DASHSCOPE_BASE_URL",
        default_model="qwen-plus",
        aliases=("dashscope", "qwen", "aliyun"),
    ),
    ProviderDef(
        id="zai",
        name="Z.AI (GLM)",
        transport="openai_chat",
        base_url="https://api.z.ai/api/paas/v4",
        api_key_env_vars=("ZAI_API_KEY", "GLM_API_KEY", "Z_AI_API_KEY"),
        base_url_env_var="GLM_BASE_URL",
        default_model="glm-4.5",
        aliases=("glm", "z-ai", "z.ai", "zhipu"),
    ),
    ProviderDef(
        id="kimi",
        name="Kimi (Moonshot)",
        transport="openai_chat",
        base_url="https://api.moonshot.ai/v1",
        api_key_env_vars=("MOONSHOT_API_KEY", "KIMI_API_KEY"),
        base_url_env_var="KIMI_BASE_URL",
        default_model="moonshot-v1-8k",
        aliases=("moonshot", "kimi-for-coding"),
    ),
    ProviderDef(
        id="minimax",
        name="MiniMax",
        transport="anthropic_messages",
        base_url="https://api.minimax.io/anthropic",
        api_key_env_vars=("MINIMAX_API_KEY",),
        base_url_env_var="MINIMAX_BASE_URL",
        default_model="MiniMax-M1",
    ),
    ProviderDef(
        id="perplexity",
        name="Perplexity",
        transport="openai_chat",
        base_url="https://api.perplexity.ai",
        api_key_env_vars=("PERPLEXITY_API_KEY",),
        base_url_env_var="PERPLEXITY_BASE_URL",
        default_model="sonar",
    ),
    ProviderDef(
        id="novita",
        name="Novita AI",
        transport="openai_chat",
        base_url="https://api.novita.ai/v3/openai",
        api_key_env_vars=("NOVITA_API_KEY",),
        base_url_env_var="NOVITA_BASE_URL",
        default_model="meta-llama/llama-3.3-70b-instruct",
        aliases=("novita-ai",),
        is_aggregator=True,
    ),
    ProviderDef(
        id="nebius",
        name="Nebius Token Factory",
        transport="openai_chat",
        base_url="https://api.tokenfactory.nebius.com/v1",
        api_key_env_vars=("NEBIUS_API_KEY", "NEBIUS_TOKEN_FACTORY_API_KEY"),
        base_url_env_var="NEBIUS_BASE_URL",
        default_model="meta-llama/Llama-3.3-70B-Instruct",
        aliases=("nebius-token-factory", "token-factory"),
    ),
    ProviderDef(
        id="stepfun",
        name="StepFun",
        transport="openai_chat",
        base_url="https://api.stepfun.ai/step_plan/v1",
        api_key_env_vars=("STEPFUN_API_KEY",),
        base_url_env_var="STEPFUN_BASE_URL",
        default_model="step-2-mini",
        aliases=("step",),
    ),
    ProviderDef(
        id="upstage",
        name="Upstage Solar",
        transport="openai_chat",
        base_url="https://api.upstage.ai/v1",
        api_key_env_vars=("UPSTAGE_API_KEY",),
        base_url_env_var="UPSTAGE_BASE_URL",
        default_model="solar-pro2",
        aliases=("solar",),
    ),
    ProviderDef(
        id="arcee",
        name="Arcee AI",
        transport="openai_chat",
        base_url="https://api.arcee.ai/api/v1",
        api_key_env_vars=("ARCEE_API_KEY",),
        base_url_env_var="ARCEE_BASE_URL",
        default_model="auto",
        aliases=("arcee-ai",),
    ),
    ProviderDef(
        id="vercel",
        name="Vercel AI Gateway",
        transport="openai_chat",
        base_url="https://ai-gateway.vercel.sh/v1",
        api_key_env_vars=("AI_GATEWAY_API_KEY", "VERCEL_AI_GATEWAY_API_KEY"),
        base_url_env_var="VERCEL_AI_GATEWAY_BASE_URL",
        default_model="openai/gpt-4.1-mini",
        aliases=("ai-gateway", "vercel-ai-gateway"),
        is_aggregator=True,
    ),
    ProviderDef(
        id="ollama",
        name="Ollama (Local)",
        transport="ollama_native",
        base_url="http://localhost:11434",
        api_key_env_vars=(),
        base_url_env_var="OLLAMA_BASE_URL",
        default_model="llama3.2",
        auth_type="none",
    ),
    ProviderDef(
        id="lmstudio",
        name="LM Studio (Local)",
        transport="openai_chat",
        base_url="http://127.0.0.1:1234/v1",
        api_key_env_vars=("LM_API_KEY", "LMSTUDIO_API_KEY"),
        base_url_env_var="LM_BASE_URL",
        default_model="local-model",
        aliases=("lm-studio",),
        auth_type="optional_key",
    ),
    ProviderDef(
        id="llamacpp",
        name="llama.cpp (Local)",
        transport="openai_chat",
        base_url="http://127.0.0.1:8080/v1",
        api_key_env_vars=("LLAMACPP_API_KEY",),
        base_url_env_var="LLAMACPP_BASE_URL",
        default_model="local-model",
        aliases=("llama.cpp", "llama-cpp"),
        auth_type="optional_key",
    ),
    ProviderDef(
        id="vllm",
        name="vLLM (Local)",
        transport="openai_chat",
        base_url="http://127.0.0.1:8000/v1",
        api_key_env_vars=("VLLM_API_KEY",),
        base_url_env_var="VLLM_BASE_URL",
        default_model="local-model",
        auth_type="optional_key",
    ),
    ProviderDef(
        id="custom",
        name="Custom OpenAI-Compatible",
        transport="openai_chat",
        base_url="http://127.0.0.1:8000/v1",
        api_key_env_vars=("CUSTOM_API_KEY", "OPENAI_COMPAT_API_KEY"),
        base_url_env_var="CUSTOM_BASE_URL",
        default_model="default",
        aliases=("local",),
        auth_type="optional_key",
    ),
)

_PROVIDER_BY_ID: dict[str, ProviderDef] = {p.id: p for p in PROVIDERS}
_ALIAS_MAP: dict[str, str] = {}
for _p in PROVIDERS:
    _ALIAS_MAP[_p.id.lower()] = _p.id
    for _a in _p.aliases:
        _ALIAS_MAP[_a.lower()] = _p.id


def get_provider(slug_or_alias: str) -> ProviderDef | None:
    """Resolve a provider ID or Hermes-compatible alias to its ProviderDef."""
    key = (slug_or_alias or "").strip().lower()
    canon = _ALIAS_MAP.get(key)
    if canon is None:
        return None
    return _PROVIDER_BY_ID[canon]


def resolve_provider_base_url(pdef: ProviderDef, config_override: str = "") -> str:
    """Resolve effective base URL: config override > env var > static default."""
    if config_override and config_override.strip():
        return config_override.strip().rstrip("/")
    if pdef.base_url_env_var:
        env_val = os.environ.get(pdef.base_url_env_var, "").strip()
        if env_val:
            return env_val.rstrip("/")
    return pdef.base_url.rstrip("/")


def parse_provider_model(spec: str, default_provider: str = "openrouter") -> tuple[ProviderDef, str]:
    """Parse `<provider>:<model>` specs without breaking OpenRouter `:free` tags.

    Examples:
      - `anthropic:claude-sonnet-4-5` -> `(anthropic, "claude-sonnet-4-5")`
      - `groq:llama-3.3-70b-versatile` -> `(groq, "llama-3.3-70b-versatile")`
      - `meta-llama/llama-3.3-70b-instruct:free` -> `(openrouter, "meta-llama/llama-3.3-70b-instruct:free")`
      - `gemini:` -> `(google, "gemini-2.5-flash")`
    """
    raw = (spec or "").strip()
    fallback_pdef = get_provider(default_provider) or _PROVIDER_BY_ID["openrouter"]
    if not raw:
        return fallback_pdef, fallback_pdef.default_model or "auto"

    if ":" in raw:
        prefix, rest = raw.split(":", 1)
        if "/" not in prefix:
            matched = get_provider(prefix)
            if matched is not None:
                model_name = rest.strip()
                if not model_name or model_name.lower() == "auto":
                    model_name = matched.default_model or "auto"
                return matched, model_name

    return fallback_pdef, raw


# ---------------------------------------------------------------------------
# Clean-room Anthropic Messages API translator
# ---------------------------------------------------------------------------


def _convert_tool_schemas_to_anthropic(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        params = fn.get("parameters")
        input_schema = params if isinstance(params, dict) else {"type": "object", "properties": {}}
        entry: dict[str, Any] = {
            "name": name,
            "description": str(fn.get("description") or ""),
            "input_schema": input_schema,
        }
        converted.append(entry)
    return converted


def build_anthropic_payload(
    *,
    model_id: str,
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    stream: bool = False,
) -> dict[str, Any]:
    """Translate OpenAI-style ChatMessages & tool schemas to Anthropic Messages API format."""
    system_parts: list[str] = []
    api_messages: list[dict[str, Any]] = []

    def _append_role(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if api_messages and api_messages[-1]["role"] == role:
            existing = api_messages[-1]["content"]
            if isinstance(existing, list):
                existing.extend(blocks)
            else:
                api_messages[-1]["content"] = [{"type": "text", "text": str(existing)}, *blocks]
        else:
            api_messages.append({"role": role, "content": blocks})

    for msg in messages:
        if msg.role == "system":
            if msg.content.strip():
                system_parts.append(msg.content.strip())
            continue
        if msg.role == "tool":
            _append_role(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id or "call_0",
                        "content": msg.content or "",
                    }
                ],
            )
            continue
        if msg.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for tc in msg.tool_calls or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    try:
                        parsed_args = json.loads(str(raw_args) or "{}")
                        if not isinstance(parsed_args, dict):
                            parsed_args = {"value": parsed_args}
                    except ValueError:
                        parsed_args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id") or "call_0"),
                        "name": str(fn.get("name") or ""),
                        "input": parsed_args,
                    }
                )
            _append_role("assistant", blocks)
            continue
        # user
        _append_role("user", [{"type": "text", "text": msg.content or ""}])

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": api_messages,
        "max_tokens": max(1, int(max_tokens)),
        "temperature": temperature,
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    if tools:
        anth_tools = _convert_tool_schemas_to_anthropic(tools)
        if anth_tools:
            payload["tools"] = anth_tools
    if stream:
        payload["stream"] = True
    return payload


def parse_anthropic_response(data: dict[str, Any]) -> tuple[str, list[ToolCall], str, int, int]:
    """Parse an Anthropic `/v1/messages` response payload."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in data.get("content") or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text") or ""))
        elif btype == "tool_use":
            args = block.get("input")
            parsed_args = args if isinstance(args, dict) else {}
            tool_calls.append(
                ToolCall(
                    call_id=str(block.get("id") or f"call_{len(tool_calls)}"),
                    name=str(block.get("name") or ""),
                    arguments=parsed_args,
                    source="native",
                )
            )
    stop_reason = str(data.get("stop_reason") or "end_turn")
    if stop_reason == "end_turn":
        finish_reason = "stop"
    elif stop_reason == "tool_use":
        finish_reason = "tool_calls"
    else:
        finish_reason = stop_reason
    usage = data.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    return "\n".join(text_parts), tool_calls, finish_reason, in_tok, out_tok
