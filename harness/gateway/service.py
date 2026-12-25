"""Gateway lifecycle manager (setup, foreground run, detached daemon start/stop/status/send)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from harness.config.manager import ConfigManager
from harness.gateway.base import OutboundMessage
from harness.gateway.platforms.discord import DiscordAdapter
from harness.gateway.platforms.slack import SlackAdapter
from harness.gateway.platforms.telegram import TelegramAdapter
from harness.gateway.platforms.webhook import WebhookGatewayServer
from harness.gateway.router import GatewayRouter


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class GatewayServiceManager:
    """Manages the local Iris Agent messaging gateway service."""

    def __init__(self, iris_home: Path | None = None) -> None:
        self.cm = ConfigManager(iris_home=iris_home)
        self.gateway_dir = self.cm.gateway_dir
        self.pid_path = self.gateway_dir / "gateway.pid"
        self.state_path = self.gateway_dir / "gateway_state.json"
        self.log_path = self.gateway_dir / "gateway.log"

    def setup_summary(self) -> str:
        host = self.cm.get("gateway.host", "127.0.0.1")
        port = self.cm.get("gateway.port", 8787)
        return (
            "Iris Agent Gateway Setup\n"
            f"  Config file: {self.cm.config_path}\n"
            f"  Env file:    {self.cm.env_path}\n"
            f"  HTTP server: http://{host}:{port}\n"
            "  Supported env tokens:\n"
            "    - IRIS_GATEWAY_TOKEN (optional bearer auth for /v1/message & /hooks/*)\n"
            "    - TELEGRAM_BOT_TOKEN\n"
            "    - SLACK_BOT_TOKEN / SLACK_WEBHOOK_URL / SLACK_SIGNING_SECRET\n"
            "    - DISCORD_BOT_TOKEN / DISCORD_WEBHOOK_URL\n"
            "  Enable platforms in config.yaml under `gateway.platforms`."
        )

    def status(self) -> dict[str, Any]:
        pid = None
        running = False
        if self.pid_path.is_file():
            try:
                pid = int(self.pid_path.read_text(encoding="utf-8").strip())
                running = _pid_alive(pid)
            except ValueError:
                pid = None
        state: dict[str, Any] = {}
        if self.state_path.is_file():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state = {}
        return {
            "running": running,
            "pid": pid,
            "host": state.get("host", self.cm.get("gateway.host", "127.0.0.1")),
            "port": state.get("port", self.cm.get("gateway.port", 8787)),
            "log_path": str(self.log_path),
        }

    def start_daemon(self) -> dict[str, Any]:
        self.cm.ensure_dirs()
        cur = self.status()
        if cur["running"]:
            return {"ok": True, "already_running": True, **cur}
        host = str(self.cm.get("gateway.host", "127.0.0.1"))
        port = int(self.cm.get("gateway.port", 8787))
        env = dict(os.environ)
        env["IRIS_HOME"] = str(self.cm.home)
        log_fh = open(self.log_path, "a", encoding="utf-8")
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": log_fh,
            "stderr": log_fh,
            "env": env,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            [sys.executable, "-m", "harness.cli.main", "gateway", "run", "--host", host, "--port", str(port)],
            **kwargs,
        )
        self.pid_path.write_text(str(proc.pid), encoding="utf-8")
        self.state_path.write_text(json.dumps({"pid": proc.pid, "host": host, "port": port}, indent=2), encoding="utf-8")
        return {"ok": True, "started": True, "pid": proc.pid, "host": host, "port": port, "log_path": str(self.log_path)}

    def stop_daemon(self) -> dict[str, Any]:
        if not self.pid_path.is_file():
            return {"ok": True, "stopped": False, "reason": "not running"}
        try:
            pid = int(self.pid_path.read_text(encoding="utf-8").strip())
        except ValueError:
            self.pid_path.unlink(missing_ok=True)
            return {"ok": True, "stopped": False, "reason": "invalid pid file"}
        if _pid_alive(pid):
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, check=False)
                else:
                    os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        self.pid_path.unlink(missing_ok=True)
        return {"ok": True, "stopped": True, "pid": pid}

    async def run_foreground(self, *, host: str | None = None, port: int | None = None) -> None:
        self.cm.ensure_dirs()
        bind_host = host or str(self.cm.get("gateway.host", "127.0.0.1"))
        bind_port = int(port if port is not None else self.cm.get("gateway.port", 8787))
        auth_token = os.environ.get("IRIS_GATEWAY_TOKEN") or str(self.cm.get("gateway.auth_token", ""))
        router = GatewayRouter(
            iris_home=self.cm.home,
            allowed_users=self.cm.get("gateway.allowed_users", []),
            allowed_chats=self.cm.get("gateway.allowed_chats", []),
        )
        server = WebhookGatewayServer(router, host=bind_host, port=bind_port, auth_token=auth_token)
        actual_port = await server.start()
        self.pid_path.write_text(str(os.getpid()), encoding="utf-8")
        self.state_path.write_text(
            json.dumps({"pid": os.getpid(), "host": bind_host, "port": actual_port}, indent=2),
            encoding="utf-8",
        )
        try:
            await server.serve_forever()
        finally:
            self.pid_path.unlink(missing_ok=True)

    async def send_message(self, platform: str, target: str, text: str) -> dict[str, Any]:
        plat = platform.lower()
        msg = OutboundMessage(platform=plat, chat_id=target, text=text)
        if plat == "telegram":
            tok = os.environ.get("TELEGRAM_BOT_TOKEN", "")
            return await TelegramAdapter(tok).send_message(msg)
        if plat == "slack":
            return await SlackAdapter(
                bot_token=os.environ.get("SLACK_BOT_TOKEN", ""),
                webhook_url=os.environ.get("SLACK_WEBHOOK_URL", ""),
            ).send_message(msg)
        if plat == "discord":
            return await DiscordAdapter(
                bot_token=os.environ.get("DISCORD_BOT_TOKEN", ""),
                webhook_url=os.environ.get("DISCORD_WEBHOOK_URL", ""),
            ).send_message(msg)
        return {"ok": False, "error": f"Unsupported platform '{platform}'"}
