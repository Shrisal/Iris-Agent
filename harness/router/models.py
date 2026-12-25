"""Data models for LLM routing, messages, tool calls, and responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    """Agent roles with tailored model shortlists."""

    PLANNER = "planner"
    EXECUTOR = "executor"
    VERIFIER = "verifier"
    LIBRARIAN = "librarian"


@dataclass
class ModelInfo:
    """Normalized metadata for a candidate model endpoint."""

    model_id: str
    name: str
    provider: str = "openrouter"  # "openrouter" or "ollama"
    context_length: int = 8192
    prompt_cost: float = -1.0  # -1 means unknown (rejected by Lock 1)
    completion_cost: float = -1.0
    request_cost: float = -1.0
    image_cost: float = -1.0
    supports_native_tools: bool = False
    supports_reasoning: bool = False
    is_hybrid_reasoning: bool = False
    speed_score: float = 0.5  # 0.0 - 1.0 heuristic
    description: str = ""
    raw_supported_params: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "name": self.name,
            "provider": self.provider,
            "ctx": self.context_length,
            "native_tools": self.supports_native_tools,
            "reasoning": self.supports_reasoning,
        }


@dataclass
class ToolCall:
    """Normalized tool invocation from native JSON or structured-text shim."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    source: str = "native"  # "native" or "shim"
    parse_error: str | None = None


@dataclass
class ChatMessage:
    """OpenAI-compatible chat message with optional tool metadata."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    def to_api_dict(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name is not None:
            msg["name"] = self.name
        if self.tool_call_id is not None:
            msg["tool_call_id"] = self.tool_call_id
        if self.tool_calls is not None:
            msg["tool_calls"] = self.tool_calls
        return msg


@dataclass
class LLMResponse:
    """Normalized response returned by the router."""

    content: str
    model_id: str
    provider: str  # "openrouter" or "ollama"
    cost_usd: float = 0.0
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0
    used_tool_shim: bool = False
    finish_reason: str = "stop"
    raw_provider_name: str | None = None
