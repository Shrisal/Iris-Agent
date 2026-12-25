"""Budget-guarded CronRunner with local Markdown inbox and Gateway delivery."""

from __future__ import annotations

import asyncio
import datetime as dt
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from harness.cron.store import CronJob, CronRunRecord, CronStore


class CronRunner:
    """Executes scheduled jobs enforcing per-job SpendLedger caps."""

    def __init__(self, store: CronStore, iris_home: Path) -> None:
        self.store = store
        self.iris_home = Path(iris_home)
        self.inbox_dir = self.iris_home / "inbox"

    def _deliver_inbox(self, job: CronJob, record: CronRunRecord) -> Path:
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
        out_path = self.inbox_dir / f"{job.name}_{stamp}.md"
        body = (
            f"# Cron Job: {job.name}\n\n"
            f"- **Status:** `{record.status}`\n"
            f"- **Cost:** `${record.cost_usd:.6f}` / cap `${job.max_run_usd:.4f}`\n"
            f"- **Prompt Tokens:** `{record.prompt_tokens}`\n"
            f"- **Schedule:** `{job.schedule_expr}`\n\n"
            f"## Summary\n\n{record.summary}\n"
        )
        if record.error:
            body += f"\n## Error\n\n```\n{record.error}\n```\n"
        out_path.write_text(body, encoding="utf-8")
        return out_path

    async def _deliver(self, job: CronJob, record: CronRunRecord) -> None:
        dest = (job.delivery or "inbox").lower()
        if dest == "inbox":
            self._deliver_inbox(job, record)
            return
        if dest in ("telegram", "slack", "discord", "webhook"):
            try:
                from harness.gateway.service import GatewayServiceManager

                mgr = GatewayServiceManager(iris_home=self.iris_home)
                await mgr.send_message(dest, job.delivery_target, f"[Cron:{job.name}] {record.summary}")
            except Exception:  # noqa: BLE001
                self._deliver_inbox(job, record)
        else:
            self._deliver_inbox(job, record)

    async def run_job(
        self,
        job: CronJob,
        *,
        app_factory: Callable[[Path], Any] | None = None,
    ) -> CronRunRecord:
        started = time.time()
        run_id = uuid.uuid4().hex[:10]
        status = "ok"
        cost_usd = 0.0
        prompt_tokens = 0
        summary = ""
        error = ""

        try:
            if app_factory is not None:
                app = app_factory(Path(job.workspace_dir))
            else:
                from harness.cli.app import HarnessApp

                app = HarnessApp(workspace_dir=Path(job.workspace_dir), iris_home=self.iris_home)
            # Enforce hard per-job SpendLedger cap
            app.config.single_task_cap_usd = min(float(app.config.single_task_cap_usd), float(job.max_run_usd))
            res = await app.run_user_turn(job.prompt)
            summary = str(getattr(res, "answer", "") or "").strip()
            cost_usd = float(getattr(app.telemetry, "total_cost_usd", 0.0))
            prompt_tokens = int(getattr(app.telemetry, "total_prompt_tokens", 0))
            if cost_usd > job.max_run_usd:
                status = "cap_exceeded"
        except Exception as exc:  # noqa: BLE001
            status = "error"
            error = str(exc)[:600]
            summary = f"Failed: {error}"

        record = CronRunRecord(
            run_id=run_id,
            job_id=job.job_id,
            started_at=started,
            finished_at=time.time(),
            status=status,
            cost_usd=cost_usd,
            prompt_tokens=prompt_tokens,
            summary=summary,
            error=error,
        )
        self.store.record_run(job, record)
        await self._deliver(job, record)
        return record

    async def tick(
        self,
        *,
        now_ts: float | None = None,
        app_factory: Callable[[Path], Any] | None = None,
    ) -> list[CronRunRecord]:
        results: list[CronRunRecord] = []
        for job in self.store.due_jobs(now_ts=now_ts):
            results.append(await self.run_job(job, app_factory=app_factory))
        return results

    async def run_daemon(self, *, interval_sec: float = 30.0) -> None:
        print(f"Iris cron daemon started (poll interval={interval_sec}s)", flush=True)
        while True:
            await self.tick()
            await asyncio.sleep(interval_sec)
