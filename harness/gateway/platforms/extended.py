"""Extended messaging gateway adapters: WhatsApp, Signal, Matrix & Email (IMAP/SMTP)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ApprovalPrompt:
    """Interactive inline Approve/Deny confirmation formatted per messaging platform."""

    request_id: str
    summary: str
    risk_level: str = "medium"

    def render_text(self) -> str:
        return (
            f"[Iris Approval Required | risk={self.risk_level} | id={self.request_id}]\n"
            f"{self.summary}\n"
            f"Reply: /approve {self.request_id}  or  /deny {self.request_id}  (or /undo after edits)"
        )


class WhatsAppAdapter:
    """WhatsApp Business Cloud API adapter stub/payload builder."""

    platform = "whatsapp"

    def __init__(self, phone_number_id: str = "", access_token: str = "") -> None:
        self.phone_number_id = phone_number_id
        self.access_token = access_token

    def build_send_payload(self, to: str, text: str) -> dict[str, Any]:
        return {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "text",
            "text": {"body": text[:4096]},
        }


class SignalAdapter:
    """Signal adapter communicating with a local `signal-cli` JSON-RPC bridge."""

    platform = "signal"

    def __init__(self, account: str = "", rpc_url: str = "http://127.0.0.1:8080/api/v1/rpc") -> None:
        self.account = account
        self.rpc_url = rpc_url

    def build_rpc_payload(self, recipient: str, text: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "send",
            "params": {"account": self.account, "recipient": [recipient], "message": text},
        }


class MatrixAdapter:
    """Matrix client-server room message adapter."""

    platform = "matrix"

    def __init__(self, homeserver: str = "https://matrix.org", access_token: str = "") -> None:
        self.homeserver = homeserver.rstrip("/")
        self.access_token = access_token

    def build_send_payload(self, text: str) -> dict[str, Any]:
        return {"msgtype": "m.text", "body": text}


class EmailAdapter:
    """IMAP/SMTP email digest and command adapter."""

    platform = "email"

    def __init__(self, smtp_host: str = "", imap_host: str = "", address: str = "") -> None:
        self.smtp_host = smtp_host
        self.imap_host = imap_host
        self.address = address

    def build_message_dict(self, to: str, subject: str, body: str) -> dict[str, str]:
        return {"from": self.address, "to": to, "subject": subject, "body": body}
