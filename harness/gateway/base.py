"""Abstract message models and platform adapter interface for the gateway."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class IncomingMessage:
    """Normalized inbound message from any messaging platform."""

    platform: str
    chat_id: str
    user_id: str
    text: str
    message_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutboundMessage:
    """Normalized outbound reply destined for a messaging platform."""

    platform: str
    chat_id: str
    text: str
    reply_to_message_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class PlatformAdapter(ABC):
    """Base class for Telegram, Slack, Discord, and webhook platform adapters."""

    name: str = "base"

    @abstractmethod
    async def send_message(self, message: OutboundMessage) -> dict[str, Any]:
        """Deliver an outbound message to the platform."""

    async def poll(self) -> list[IncomingMessage]:
        """Optional polling hook for pull-based platforms (e.g. Telegram)."""
        return []

    async def health_check(self) -> dict[str, Any]:
        """Return adapter readiness status."""
        return {"platform": self.name, "ok": True}
