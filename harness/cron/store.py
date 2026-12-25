"""SQLite schedule store for budget-guarded Iris Agent cron jobs."""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from harness.cron.parser import compute_next_run, parse_schedule


@dataclass
class CronJob:
    job_id: str
    name: str
    schedule_expr: str
    cron_expr: str
    prompt: str
    workspace_dir: str
    max_run_usd: float = 0.03
    delivery: str = "inbox"
    delivery_target: str = ""
    enabled: bool = True
    one_shot: bool = False
    next_run_at: float = 0.0
    last_run_at: float = 0.0
    last_status: str = ""
    last_cost_usd: float = 0.0
    created_at: float = 0.0


@dataclass
class CronRunRecord:
    run_id: str
    job_id: str
    started_at: float
    finished_at: float
    status: str
    cost_usd: float
    prompt_tokens: int
    summary: str
    error: str = ""


class CronStore:
    """Thread-safe SQLite persistence for scheduled jobs and run receipts."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schedules (
                    job_id TEXT PRIMARY KEY,
                    name TEXT UNIQUE NOT NULL,
                    schedule_expr TEXT NOT NULL,
                    cron_expr TEXT NOT NULL DEFAULT '',
                    prompt TEXT NOT NULL,
                    workspace_dir TEXT NOT NULL,
                    max_run_usd REAL NOT NULL DEFAULT 0.03,
                    delivery TEXT NOT NULL DEFAULT 'inbox',
                    delivery_target TEXT NOT NULL DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    one_shot INTEGER NOT NULL DEFAULT 0,
                    next_run_at REAL NOT NULL DEFAULT 0,
                    last_run_at REAL NOT NULL DEFAULT 0,
                    last_status TEXT NOT NULL DEFAULT '',
                    last_cost_usd REAL NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS schedule_runs (
                    run_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    finished_at REAL NOT NULL,
                    status TEXT NOT NULL,
                    cost_usd REAL NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    summary TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT ''
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_job(r: sqlite3.Row) -> CronJob:
        return CronJob(
            job_id=str(r["job_id"]),
            name=str(r["name"]),
            schedule_expr=str(r["schedule_expr"]),
            cron_expr=str(r["cron_expr"]),
            prompt=str(r["prompt"]),
            workspace_dir=str(r["workspace_dir"]),
            max_run_usd=float(r["max_run_usd"]),
            delivery=str(r["delivery"]),
            delivery_target=str(r["delivery_target"]),
            enabled=bool(r["enabled"]),
            one_shot=bool(r["one_shot"]),
            next_run_at=float(r["next_run_at"]),
            last_run_at=float(r["last_run_at"]),
            last_status=str(r["last_status"]),
            last_cost_usd=float(r["last_cost_usd"]),
            created_at=float(r["created_at"]),
        )

    def add_job(
        self,
        *,
        name: str,
        schedule_expr: str,
        prompt: str,
        workspace_dir: str | Path,
        max_run_usd: float = 0.03,
        delivery: str = "inbox",
        delivery_target: str = "",
    ) -> CronJob:
        if max_run_usd <= 0:
            raise ValueError("max_run_usd must be > 0 (every scheduled job requires a spend cap).")
        parsed = parse_schedule(schedule_expr)
        now = time.time()
        job_id = uuid.uuid4().hex[:10]
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO schedules (
                    job_id, name, schedule_expr, cron_expr, prompt, workspace_dir,
                    max_run_usd, delivery, delivery_target, enabled, one_shot,
                    next_run_at, last_run_at, last_status, last_cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 0, '', 0, ?)
                """,
                (
                    job_id,
                    name.strip(),
                    schedule_expr.strip(),
                    parsed.cron_expr,
                    prompt.strip(),
                    str(Path(workspace_dir).resolve()),
                    float(max_run_usd),
                    delivery.strip().lower() or "inbox",
                    delivery_target.strip(),
                    1 if parsed.one_shot else 0,
                    parsed.next_run_ts,
                    now,
                ),
            )
            self._conn.commit()
        job = self.get_job(name.strip())
        assert job is not None
        return job

    def list_jobs(self) -> list[CronJob]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM schedules ORDER BY name").fetchall()
        return [self._row_to_job(r) for r in rows]

    def get_job(self, name_or_id: str) -> CronJob | None:
        key = (name_or_id or "").strip()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM schedules WHERE name = ? OR job_id = ?",
                (key, key),
            ).fetchone()
        return self._row_to_job(row) if row else None

    def remove_job(self, name_or_id: str) -> bool:
        job = self.get_job(name_or_id)
        if job is None:
            return False
        with self._lock:
            self._conn.execute("DELETE FROM schedules WHERE job_id = ?", (job.job_id,))
            self._conn.commit()
        return True

    def due_jobs(self, now_ts: float | None = None) -> list[CronJob]:
        ts = time.time() if now_ts is None else now_ts
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM schedules WHERE enabled = 1 AND next_run_at <= ? ORDER BY next_run_at",
                (ts,),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def record_run(self, job: CronJob, record: CronRunRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO schedule_runs
                    (run_id, job_id, started_at, finished_at, status, cost_usd, prompt_tokens, summary, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.job_id,
                    record.started_at,
                    record.finished_at,
                    record.status,
                    float(record.cost_usd),
                    int(record.prompt_tokens),
                    record.summary[:2000],
                    record.error[:1000],
                ),
            )
            if job.one_shot:
                enabled = 0
                next_ts = 0.0
            else:
                enabled = 1
                next_ts = compute_next_run(job.cron_expr) if job.cron_expr else (time.time() + 3600.0)
            self._conn.execute(
                """
                UPDATE schedules
                SET enabled = ?, next_run_at = ?, last_run_at = ?, last_status = ?, last_cost_usd = ?
                WHERE job_id = ?
                """,
                (enabled, next_ts, record.finished_at, record.status, float(record.cost_usd), job.job_id),
            )
            self._conn.commit()

    def list_runs(self, job_id: str | None = None, limit: int = 20) -> list[CronRunRecord]:
        with self._lock:
            if job_id:
                rows = self._conn.execute(
                    "SELECT * FROM schedule_runs WHERE job_id = ? ORDER BY started_at DESC LIMIT ?",
                    (job_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM schedule_runs ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            CronRunRecord(
                run_id=str(r["run_id"]),
                job_id=str(r["job_id"]),
                started_at=float(r["started_at"]),
                finished_at=float(r["finished_at"]),
                status=str(r["status"]),
                cost_usd=float(r["cost_usd"]),
                prompt_tokens=int(r["prompt_tokens"]),
                summary=str(r["summary"]),
                error=str(r["error"]),
            )
            for r in rows
        ]
