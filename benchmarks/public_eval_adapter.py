"""Public standard benchmark adapters (BFCL Multi-Turn Mini & SWE-bench Verified Mini)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.hermes_baseline import HermesBaselineAgent
from benchmarks.run_benchmarks import _build_ours
from harness.config.settings import HarnessConfig
from harness.context.session import SessionThread
from harness.router.router import AdaptiveModelRouter
from harness.tools.web_firewall import WebFirewall

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass
class PublicEvalRow:
    suite: str
    task_id: str
    harness_name: str
    model_id: str
    passed: bool
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    wall_ms: float
    error: str = ""


def load_bfcl_mini_tasks(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or (DATA_DIR / "bfcl_mini.json")
    return json.loads(target.read_text(encoding="utf-8"))


def load_swebench_tasks(path: Path | None = None) -> list[dict[str, Any]]:
    """Load SWE-bench tasks from JSON array or JSONL format."""
    target = path or (DATA_DIR / "swebench_mini.json")
    raw = target.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if target.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    return json.loads(raw)


def grade_bfcl_task(workspace_dir: Path, task: dict[str, Any], final_answer: str = "") -> bool:
    """Deterministically verify BFCL Mini task state on disk (and expected answer token)."""
    proc = subprocess.run(
        [sys.executable, "-c", task["verify_cmd"]],
        cwd=str(workspace_dir),
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    if proc.returncode != 0:
        return False
    expected = str(task.get("expected_in_answer") or "").strip()
    if expected and expected not in (final_answer or ""):
        return False
    return True


def grade_swebench_task(workspace_dir: Path, task: dict[str, Any]) -> bool:
    """Run deterministic unit-test command for a SWE-bench Mini task."""
    cmd = task.get("test_cmd") or [sys.executable, "-m", "unittest"]
    if cmd and cmd[0] == "python":
        cmd = [sys.executable, *cmd[1:]]
    proc = subprocess.run(
        cmd,
        cwd=str(workspace_dir),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    return proc.returncode == 0


async def run_bfcl_mini(
    workspace_root: Path,
    *,
    model_id: str,
    api_key: str,
    limit: int = 4,
    cap_usd: float = 0.08,
) -> dict[str, Any]:
    """Run Iris Agent vs. Hermes Baseline on the bundled BFCL Multi-Turn Mini subset."""
    tasks = load_bfcl_mini_tasks()[: max(1, limit)]
    rows: list[PublicEvalRow] = []

    for task in tasks:
        for harness_name in ("iris", "hermes_baseline"):
            ws = workspace_root / f"{task['id']}_{harness_name}"
            ws.mkdir(parents=True, exist_ok=True)
            (ws / task["filename"]).write_text(task["initial_code"], encoding="utf-8")

            cfg = HarnessConfig(
                workspace_dir=ws,
                preferred_model_id=model_id,
                single_task_cap_usd=min(0.02, cap_usd),
                benchmark_run_cap_usd=cap_usd,
                max_executor_turns_per_step=10,
            )
            router = AdaptiveModelRouter(cfg, api_key=api_key)
            t0 = time.perf_counter()
            answer = ""
            p_tok = 0
            c_tok = 0
            cost = 0.0
            err = ""
            try:
                if harness_name == "iris":
                    sess = SessionThread(max_pairs=4)
                    engine, store, tel = _build_ours(ws, ws / ".harness_data", router, WebFirewall(resolve_dns=False))
                    engine.session = sess
                    try:
                        for prompt in task["turns"]:
                            res = await engine.run_task(prompt)
                            answer = res.answer
                        p_tok = tel.total_prompt_tokens
                        c_tok = tel.total_completion_tokens
                        cost = tel.total_cost_usd
                    finally:
                        store.close()
                else:
                    agent = HermesBaselineAgent(cfg, router, ws, max_turns=10)
                    joined_prompt = "\n".join(task["turns"])
                    bres = await agent.run_task(joined_prompt)
                    answer = bres.answer
                    p_tok = bres.prompt_tokens
                    c_tok = bres.completion_tokens
                    cost = bres.cost_usd
            except Exception as exc:  # noqa: BLE001
                err = str(exc)[:300]
            wall_ms = (time.perf_counter() - t0) * 1000.0
            passed = grade_bfcl_task(ws, task, answer)
            rows.append(
                PublicEvalRow(
                    suite="bfcl_mini",
                    task_id=task["id"],
                    harness_name=harness_name,
                    model_id=model_id,
                    passed=passed,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cost_usd=round(cost, 6),
                    wall_ms=round(wall_ms, 1),
                    error=err,
                )
            )
    return {
        "suite": "bfcl_mini",
        "model_id": model_id,
        "tasks_run": len(tasks),
        "rows": [asdict(r) for r in rows],
    }
