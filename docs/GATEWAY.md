# Messaging Gateway Guide

Iris Agent ships a lightweight, dependency-free messaging gateway connecting **Telegram**, **Slack**, **Discord**, and local **HTTP webhooks** to isolated per-chat sessions.

## Quickstart

```bash
iris gateway setup     # Show config paths and supported env tokens
iris gateway run       # Run in the foreground
iris gateway start     # Start detached background daemon
iris gateway status    # Check running state and PID
iris gateway stop      # Stop background daemon
iris gateway send <platform> <target> "<message>"
```

## HTTP Endpoints

When running on `127.0.0.1:8787` (default):

- `GET /health` — Readiness and active session count.
- `POST /v1/message` — JSON `{platform, chat_id, user_id, text}` -> `{ok, platform, chat_id, reply}`.
- `POST /hooks/telegram` | `/hooks/slack` | `/hooks/discord` — Platform webhook endpoints (handles Slack URL verification `challenge`).

## Security

- Set `IRIS_GATEWAY_TOKEN` in `~/.iris/.env` (or `gateway.auth_token` in `~/.iris/config.yaml`) to require `Authorization: Bearer <token>`.
- Configure `gateway.allowed_users` and `gateway.allowed_chats` to restrict access.
