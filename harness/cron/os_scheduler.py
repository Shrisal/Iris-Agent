"""Native OS scheduler integration (Windows Task Scheduler, macOS launchd, Linux systemd)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any


class OSSchedulerManager:
    """Generates and optionally installs OS-native periodic triggers for `iris cron tick`."""

    TASK_NAME = "IrisAgentCron"

    def __init__(self, *, python_exe: str | None = None, platform: str | None = None) -> None:
        self.python_exe = python_exe or sys.executable
        self.platform = (platform or ("windows" if os.name == "nt" else sys.platform)).lower()

    def build_tick_command(self) -> str:
        return f'"{self.python_exe}" -m harness.cli.main cron tick'

    def generate_definition(self) -> dict[str, Any]:
        cmd = self.build_tick_command()
        if self.platform.startswith("win"):
            return {
                "platform": "windows",
                "install_cmd": [
                    "schtasks",
                    "/Create",
                    "/SC",
                    "MINUTE",
                    "/MO",
                    "1",
                    "/TN",
                    self.TASK_NAME,
                    "/TR",
                    cmd,
                    "/F",
                ],
                "uninstall_cmd": ["schtasks", "/Delete", "/TN", self.TASK_NAME, "/F"],
            }
        if self.platform == "darwin":
            plist_path = Path.home() / "Library" / "LaunchAgents" / "com.iris-agent.cron.plist"
            plist_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
                '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
                "<plist version=\"1.0\"><dict>\n"
                "  <key>Label</key><string>com.iris-agent.cron</string>\n"
                "  <key>ProgramArguments</key><array>\n"
                f"    <string>{self.python_exe}</string><string>-m</string>"
                "<string>harness.cli.main</string><string>cron</string><string>tick</string>\n"
                "  </array>\n"
                "  <key>StartInterval</key><integer>60</integer>\n"
                "  <key>RunAtLoad</key><true/>\n"
                "</dict></plist>\n"
            )
            return {
                "platform": "macos",
                "plist_path": str(plist_path),
                "plist_content": plist_xml,
                "install_cmd": ["launchctl", "load", str(plist_path)],
                "uninstall_cmd": ["launchctl", "unload", str(plist_path)],
            }
        unit_dir = Path.home() / ".config" / "systemd" / "user"
        service = (
            "[Unit]\nDescription=Iris Agent Cron Tick\n\n"
            f"[Service]\nType=oneshot\nExecStart={self.python_exe} -m harness.cli.main cron tick\n"
        )
        timer = (
            "[Unit]\nDescription=Run Iris Agent Cron every minute\n\n"
            "[Timer]\nOnBootSec=30s\nOnUnitActiveSec=60s\n\n"
            "[Install]\nWantedBy=timers.target\n"
        )
        return {
            "platform": "linux",
            "service_path": str(unit_dir / "iris-cron.service"),
            "service_content": service,
            "timer_path": str(unit_dir / "iris-cron.timer"),
            "timer_content": timer,
            "install_cmd": ["systemctl", "--user", "enable", "--now", "iris-cron.timer"],
            "uninstall_cmd": ["systemctl", "--user", "disable", "--now", "iris-cron.timer"],
        }

    def install(self, *, dry_run: bool = False) -> dict[str, Any]:
        defn = self.generate_definition()
        if dry_run:
            return {"ok": True, "dry_run": True, **defn}
        if defn["platform"] == "macos":
            p = Path(defn["plist_path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(defn["plist_content"], encoding="utf-8")
        elif defn["platform"] == "linux":
            sp = Path(defn["service_path"])
            tp = Path(defn["timer_path"])
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(defn["service_content"], encoding="utf-8")
            tp.write_text(defn["timer_content"], encoding="utf-8")
        proc = subprocess.run(defn["install_cmd"], capture_output=True, text=True, check=False)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            **defn,
        }

    def uninstall(self, *, dry_run: bool = False) -> dict[str, Any]:
        defn = self.generate_definition()
        if dry_run:
            return {"ok": True, "dry_run": True, **defn}
        proc = subprocess.run(defn["uninstall_cmd"], capture_output=True, text=True, check=False)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            **defn,
        }
