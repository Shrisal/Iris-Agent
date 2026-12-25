"""Iris Agent multi-platform messaging gateway."""

from harness.gateway.base import IncomingMessage, OutboundMessage, PlatformAdapter
from harness.gateway.router import GatewayRouter
from harness.gateway.service import GatewayServiceManager

__all__ = [
    "GatewayRouter",
    "GatewayServiceManager",
    "IncomingMessage",
    "OutboundMessage",
    "PlatformAdapter",
]
