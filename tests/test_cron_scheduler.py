"""Unit tests for Phase 3.2: `iris cron` parser, SQLite store, runner, OS scheduler & CLI."""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from types import SimpleNamespace

from harness.cli.app import HarnessApp
from harness.cli.main import build_parser
from harness.cron.os_scheduler import OSSchedulerManager
from harness.cron.parser import compute_next_run, parse_schedule
from harness.cron.runner import CronRunner
from harness.cron.store import CronStore


def test_parse_schedule_cron_and_natural_language() -> None:
    now = dt.datetime(2026, 12, 25, 10, 0, tzinfo=dt.timezone.utc)
    p_cron = parse_schedule("*/15 * * * *", now=now)
    assert p_cron.cron_expr == "*/15 * * * *" and not p_cron.one_shot

    p_wd = parse_schedule("every weekday at 8:30am", now=now)
    assert p_wd.cron_expr == "30 8 * * 1-5"

    p_day = parse_schedule("daily at 9pm", now=now)
    assert p_day.cron_expr == "0 21 * * *"

    p_sun = parse_schedule("every Sunday at 6pm", now=now)
    assert p_sun.cron_expr == "0 18 * * 0"

    p_min = parse_schedule("every 10 minutes", now=now)
    assert p_min.cron_expr == "*/10 * * * *"

    p_once = parse_schedule("in 45 minutes", now=now)
    assert p_once.one_shot and abs(p_once.next_run_ts - (now.timestamp() + 45 * 60)) < 1.0

    nxt = compute_next_run("0 9 * * *", after=now)
    assert nxt > now.timestamp()


def test_cron_store_runner_cap_and_inbox_delivery(tmp_path: Path) -> None:
    store = CronStore(tmp_path / "cron.db")
    job = store.add_job(
        name="audit",
        schedule_expr="every day at 8am",
        prompt="Summarize changes",
        workspace_dir=tmp_path,
        max_run_usd=0.02,
        delivery="inbox",
    )
    assert store.get_job("audit") is not None
    assert len(store.list_jobs()) == 1

    seen_caps: list[float] = []

    class _FakeApp:
        def __init__(self) -> None:
            self.config = SimpleNamespace(single_task_cap_usd=0.50)
            self.telemetry = SimpleNamespace(total_cost_usd=0.005, total_prompt_tokens=1200)

        async def run_user_turn(self, prompt: str):
            seen_caps.append(self.config.single_task_cap_usd)
            return SimpleNamespace(answer="All checks green.")

    runner = CronRunner(store, tmp_path / ".iris")
    rec = asyncio.run(runner.run_job(job, app_factory=lambda _ws: _FakeApp()))
    assert rec.status == "ok"
    assert seen_caps == [0.02]
    inbox_files = list((tmp_path / ".iris" / "inbox").glob("audit_*.md"))
    assert len(inbox_files) == 1
    assert "All checks green." in inbox_files[0].read_text(encoding="utf-8")
    assert len(store.list_runs(job.job_id)) == 1
    assert store.remove_job("audit") is True
    store.close()


def test_os_scheduler_dry_run_all_platforms() -> None:
    win = OSSchedulerManager(python_exe="python", platform="windows").install(dry_run=True)
    assert win["platform"] == "windows" and "schtasks" in win["install_cmd"]

    mac = OSSchedulerManager(python_exe="python", platform="darwin").install(dry_run=True)
    assert mac["platform"] == "macos" and "launchctl" in mac["install_cmd"]
    assert "com.iris-agent.cron" in mac["plist_content"]

    lin = OSSchedulerManager(python_exe="python", platform="linux").install(dry_run=True)
    assert lin["platform"] == "linux" and "systemctl" in lin["install_cmd"]
    assert "iris-cron.timer" in lin["timer_path"]


def test_cli_cron_parser_and_schedule_slash_command(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["cron", "add", "daily", "--schedule", "daily at 9am", "--prompt", "hi", "--max-usd", "0.02"]
    )
    assert args.command == "cron" and args.cron_action == "add" and args.max_usd == 0.02

    app = HarnessApp(workspace_dir=tmp_path, iris_home=tmp_path / ".iris")
    out_add = asyncio.run(app.handle_command('/schedule add check "every hour" "run checks"'.replace("every hour", "hourly")))
    assert "Scheduled 'check'" in out_add
    out_list = asyncio.run(app.handle_command("/schedule list"))
    assert "check [hourly]" in out_list
    out_rm = asyncio.run(app.handle_command("/schedule remove check"))
    assert "Removed 'check'" in out_rm
