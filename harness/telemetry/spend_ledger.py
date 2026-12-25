"""Persistent SQLite Spend Ledger & Multi-Window Circuit Breakers ($10/year budget)."""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.config.settings import HarnessConfig


class SpendLedger:
    """Thread-safe persistent SQLite USD spend ledger with budget circuit breakers."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._session_spend: float = 0.0
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spend_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    task_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_spend_ts ON spend_ledger (ts)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_spend_task ON spend_ledger (task_id)"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record(
        self,
        *,
        task_id: str,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        cost_usd: float = 0.0,
        ts: float | None = None,
    ) -> None:
        cost = max(0.0, float(cost_usd))
        now = time.time() if ts is None else float(ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO spend_ledger
                        (ts, task_id, model_id, prompt_tokens, completion_tokens, cached_tokens, cost_usd)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (now, str(task_id or "default"), model_id, int(prompt_tokens), int(completion_tokens), int(cached_tokens), cost),
                )
                self._conn.commit()
                self._session_spend += cost
            except Exception:
                self._conn.rollback()
                raise

    def session_spend(self) -> float:
        with self._lock:
            return self._session_spend

    def total_spend(self) -> float:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(SUM(cost_usd), 0.0) FROM spend_ledger").fetchone()
            return float(row[0] or 0.0)

    def task_spend(self, task_id: str) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM spend_ledger WHERE task_id = ?",
                (str(task_id or "default"),),
            ).fetchone()
            return float(row[0] or 0.0)

    def spend_since(self, since_ts: float) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM spend_ledger WHERE ts >= ?",
                (since_ts,),
            ).fetchone()
            return float(row[0] or 0.0)

    def daily_spend(self) -> float:
        now = datetime.now(timezone.utc)
        start = datetime(now.year, now.month, now.day, tzinfo=timezone.utc).timestamp()
        return self.spend_since(start)

    def monthly_spend(self) -> float:
        now = datetime.now(timezone.utc)
        start = datetime(now.year, now.month, 1, tzinfo=timezone.utc).timestamp()
        return self.spend_since(start)

    def annual_spend(self) -> float:
        now = datetime.now(timezone.utc)
        start = datetime(now.year, 1, 1, tzinfo=timezone.utc).timestamp()
        return self.spend_since(start)

    def check_budget(
        self,
        config: HarnessConfig,
        *,
        task_id: str | None = None,
        run_cap_usd: float | None = None,
    ) -> str | None:
        """Enforce all hard spend-cap circuit breakers.

        Raises `BillingFirewallError("BUDGET", ...)` if any hard cap is reached.
        Returns an optional soft-warning string if monthly spend crosses soft threshold.
        """
        from harness.router.firewall import BillingFirewallError

        if task_id is not None:
            t_spend = self.task_spend(task_id)
            if t_spend >= config.single_task_cap_usd:
                raise BillingFirewallError(
                    "BUDGET",
                    f"Single-task cap reached for '{task_id}': ${t_spend:.6f} >= ${config.single_task_cap_usd:.4f}.",
                )

        if run_cap_usd is not None:
            r_spend = self.total_spend()
            if r_spend >= run_cap_usd:
                raise BillingFirewallError(
                    "BUDGET",
                    f"Benchmark/run cap reached: ${r_spend:.6f} >= ${run_cap_usd:.4f}.",
                )

        d_spend = self.daily_spend()
        if d_spend >= config.daily_cap_usd:
            raise BillingFirewallError(
                "BUDGET",
                f"Daily cap reached: ${d_spend:.6f} >= ${config.daily_cap_usd:.4f}.",
            )

        m_spend = self.monthly_spend()
        if m_spend >= config.monthly_hard_cap_usd:
            raise BillingFirewallError(
                "BUDGET",
                f"Monthly hard cap reached: ${m_spend:.6f} >= ${config.monthly_hard_cap_usd:.4f}.",
            )

        if m_spend >= config.monthly_soft_warn_usd:
            return (
                f"Soft budget warning: monthly spend ${m_spend:.6f} "
                f">= ${config.monthly_soft_warn_usd:.2f} pace alert."
            )
        return None

    def summary(self, config: HarnessConfig) -> dict[str, Any]:
        annual = self.annual_spend()
        return {
            "session_usd": round(self.session_spend(), 6),
            "daily_usd": round(self.daily_spend(), 6),
            "daily_cap_usd": config.daily_cap_usd,
            "monthly_usd": round(self.monthly_spend(), 6),
            "monthly_soft_warn_usd": config.monthly_soft_warn_usd,
            "monthly_hard_cap_usd": config.monthly_hard_cap_usd,
            "annual_usd": round(annual, 6),
            "annual_budget_usd": config.annual_budget_usd,
            "remaining_annual_usd": round(max(0.0, config.annual_budget_usd - annual), 6),
        }

    def format_budget_report(self, config: HarnessConfig) -> str:
        s = self.summary(config)
        return (
            f"Session Spend: ${s['session_usd']:.6f}\n"
            f"Today's Spend: ${s['daily_usd']:.6f} / ${s['daily_cap_usd']:.2f} cap\n"
            f"This Month's Spend: ${s['monthly_usd']:.6f} "
            f"(warn ${s['monthly_soft_warn_usd']:.2f}, cap ${s['monthly_hard_cap_usd']:.2f})\n"
            f"Remaining Annual ${s['annual_budget_usd']:.2f} Budget: ${s['remaining_annual_usd']:.6f}"
        )
