"""GatewayRouter — routes inbound messages to isolated per-chat HarnessApp sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from harness.cli.app import HarnessApp
from harness.gateway.base import IncomingMessage, OutboundMessage


class GatewayRouter:
    """Maps `(platform, chat_id)` to isolated `HarnessApp` instances with allowlists."""

    def __init__(
        self,
        *,
        workspace_dir: Path | None = None,
        iris_home: Path | None = None,
        allowed_users: list[str] | set[str] | None = None,
        allowed_chats: list[str] | set[str] | None = None,
        app_factory: Callable[[str], HarnessApp] | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.iris_home = iris_home
        self.allowed_users = {str(u) for u in (allowed_users or []) if str(u).strip()}
        self.allowed_chats = {str(c) for c in (allowed_chats or []) if str(c).strip()}
        self._app_factory = app_factory
        self._sessions: dict[tuple[str, str], HarnessApp] = {}

    def is_authorized(self, msg: IncomingMessage) -> bool:
        if self.allowed_users and str(msg.user_id) not in self.allowed_users:
            return False
        if self.allowed_chats and str(msg.chat_id) not in self.allowed_chats:
            return False
        return True

    def get_app(self, platform: str, chat_id: str) -> HarnessApp:
        key = (platform.lower(), str(chat_id))
        app = self._sessions.get(key)
        if app is None:
            sid = f"{platform.lower()}-{chat_id}"
            if self._app_factory is not None:
                app = self._app_factory(sid)
            else:
                app = HarnessApp(
                    workspace_dir=self.workspace_dir,
                    iris_home=self.iris_home,
                    session_id=sid,
                )
            self._sessions[key] = app
        return app

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    async def handle_message(self, msg: IncomingMessage) -> OutboundMessage:
        """Authorize, dispatch slash commands or agent prompts, and return OutboundMessage."""
        if not self.is_authorized(msg):
            return OutboundMessage(
                platform=msg.platform,
                chat_id=msg.chat_id,
                text="Unauthorized: user or chat is not in the gateway allowlist.",
                reply_to_message_id=msg.message_id,
            )

        text = (msg.text or "").strip()
        if not text:
            return OutboundMessage(
                platform=msg.platform,
                chat_id=msg.chat_id,
                text="Empty message received.",
                reply_to_message_id=msg.message_id,
            )

        app = self.get_app(msg.platform, msg.chat_id)
        if text.startswith("/") or text.startswith("!"):
            reply = await app.handle_command(text)
            return OutboundMessage(
                platform=msg.platform,
                chat_id=msg.chat_id,
                text=reply,
                reply_to_message_id=msg.message_id,
            )

        if app.paused:
            return OutboundMessage(
                platform=msg.platform,
                chat_id=msg.chat_id,
                text="Execution is paused. Send '/pause off' to resume.",
                reply_to_message_id=msg.message_id,
            )

        app.last_user_prompt = text
        res = await app.engine.run_task(text, run_librarian=True, await_librarian=False)
        app.last_assistant_reply = res.answer
        return OutboundMessage(
            platform=msg.platform,
            chat_id=msg.chat_id,
            text=res.answer,
            reply_to_message_id=msg.message_id,
        )
