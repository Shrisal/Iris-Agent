"""Tier 2C tests: Gateway router, Telegram/Slack/Discord adapters, live HTTP webhook server & daemon."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from pathlib import Path

import httpx
import pytest

from harness.gateway.base import IncomingMessage, OutboundMessage
from harness.gateway.platforms.discord import DiscordAdapter
from harness.gateway.platforms.slack import SlackAdapter, verify_slack_signature
from harness.gateway.platforms.telegram import TelegramAdapter
from harness.gateway.platforms.webhook import WebhookGatewayServer
from harness.gateway.router import GatewayRouter
from harness.gateway.service import GatewayServiceManager


def test_gateway_router_allowlist_and_slash_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iris_home = tmp_path / ".iris"
    monkeypatch.setenv("IRIS_HOME", str(iris_home))

    router = GatewayRouter(
        workspace_dir=tmp_path,
        iris_home=iris_home,
        allowed_users=["u1"],
        allowed_chats=["c1"],
    )

    async def _run() -> None:
        denied = await router.handle_message(
            IncomingMessage(platform="telegram", chat_id="c1", user_id="stranger", text="/status")
        )
        assert "Unauthorized" in denied.text

        ok = await router.handle_message(
            IncomingMessage(platform="telegram", chat_id="c1", user_id="u1", text="/version")
        )
        assert "Iris Agent v" in ok.text
        assert router.active_session_count == 1

        paused = await router.handle_message(
            IncomingMessage(platform="telegram", chat_id="c1", user_id="u1", text="/pause")
        )
        assert "Paused" in paused.text

        blocked = await router.handle_message(
            IncomingMessage(platform="telegram", chat_id="c1", user_id="u1", text="hello")
        )
        assert "paused" in blocked.text.lower()

    asyncio.run(_run())


def test_telegram_adapter_poll_and_send() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("/getUpdates"):
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": [
                        {
                            "update_id": 10,
                            "message": {
                                "message_id": 99,
                                "text": "/status",
                                "chat": {"id": 42},
                                "from": {"id": 7},
                            },
                        }
                    ],
                },
            )
        if request.url.path.endswith("/sendMessage"):
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 100}})
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            tg = TelegramAdapter("fake-token", http_client=client)
            msgs = await tg.poll()
            assert len(msgs) == 1
            assert msgs[0].chat_id == "42" and msgs[0].user_id == "7"
            res = await tg.send_message(OutboundMessage(platform="telegram", chat_id="42", text="hi" * 2500))
            assert res["ok"] is True
            # Chunked into 2 messages (>4000 chars)
            assert sum(1 for p in seen if p.endswith("/sendMessage")) == 2

    asyncio.run(_run())


def test_slack_and_discord_adapters() -> None:
    secret = "shhh"
    ts = "1700000000"
    body = b'{"event":{"type":"message","channel":"C1","user":"U1","text":"hi"}}'
    sig = "v0=" + hmac.new(secret.encode(), f"v0:{ts}:".encode() + body, hashlib.sha256).hexdigest()
    assert verify_slack_signature(secret, ts, body, sig) is True
    assert verify_slack_signature(secret, ts, body, "v0=bad") is False

    def handler(request: httpx.Request) -> httpx.Response:
        if "slack.com" in str(request.url):
            return httpx.Response(200, json={"ok": True, "ts": "1.2"})
        if "discord.com" in str(request.url):
            return httpx.Response(200, json={"id": "msg1"})
        return httpx.Response(404)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            slack = SlackAdapter(bot_token="xoxb-fake", signing_secret=secret, http_client=client)
            ev = slack.parse_event(json.loads(body.decode()))
            assert ev is not None and ev.chat_id == "C1"
            assert (await slack.send_message(OutboundMessage(platform="slack", chat_id="C1", text="ok")))["ok"] is True

            discord = DiscordAdapter(bot_token="disc-fake", http_client=client)
            dres = await discord.send_message(OutboundMessage(platform="discord", chat_id="123", text="ok"))
            assert dres["ok"] is True

    asyncio.run(_run())


def test_webhook_gateway_server_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iris_home = tmp_path / ".iris"
    monkeypatch.setenv("IRIS_HOME", str(iris_home))

    router = GatewayRouter(workspace_dir=tmp_path, iris_home=iris_home)
    server = WebhookGatewayServer(router, host="127.0.0.1", port=0, auth_token="secret-tok")

    async def _run() -> None:
        port = await server.start()
        try:
            async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
                h = await client.get(f"http://127.0.0.1:{port}/health")
                assert h.status_code == 200 and h.json()["ok"] is True

                unauth = await client.post(
                    f"http://127.0.0.1:{port}/v1/message",
                    json={"platform": "webhook", "chat_id": "1", "user_id": "u", "text": "/version"},
                )
                assert unauth.status_code == 401

                ok = await client.post(
                    f"http://127.0.0.1:{port}/v1/message",
                    headers={"Authorization": "Bearer secret-tok"},
                    json={"platform": "webhook", "chat_id": "1", "user_id": "u", "text": "/version"},
                )
                assert ok.status_code == 200
                assert "Iris Agent v" in ok.json()["reply"]

                ch = await client.post(
                    f"http://127.0.0.1:{port}/hooks/slack",
                    headers={"Authorization": "Bearer secret-tok"},
                    json={"challenge": "abc123"},
                )
                assert ch.status_code == 200 and ch.json()["challenge"] == "abc123"
        finally:
            await server.stop()

    asyncio.run(_run())


def test_gateway_service_manager_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iris_home = tmp_path / ".iris"
    monkeypatch.setenv("IRIS_HOME", str(iris_home))
    mgr = GatewayServiceManager(iris_home=iris_home)
    assert "Iris Agent Gateway Setup" in mgr.setup_summary()
    st = mgr.status()
    assert st["running"] is False
    stop = mgr.stop_daemon()
    assert stop["stopped"] is False
