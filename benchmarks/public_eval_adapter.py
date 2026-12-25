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


async def run_swebench_mini(
    workspace_root: Path,
    *,
    model_id: str,
    api_key: str,
    cap_usd: float = 0.08,
) -> dict[str, Any]:
    """Run Iris Agent vs. Vanilla Flat-History ReAct Control on SWE-bench Verified Mini (3 tasks)."""
    tasks = load_swebench_tasks()
    rows: list[PublicEvalRow] = []

    for task in tasks:
        for harness_name in ("iris", "vanilla_react"):
            ws = workspace_root / f"{task['instance_id']}_{harness_name}"
            ws.mkdir(parents=True, exist_ok=True)
            for fname, body in (task.get("files") or {}).items():
                (ws / fname).write_text(body, encoding="utf-8")

            cfg = HarnessConfig(
                workspace_dir=ws,
                preferred_model_id=model_id,
                single_task_cap_usd=min(0.025, cap_usd),
                benchmark_run_cap_usd=cap_usd,
                max_executor_turns_per_step=10,
            )
            router = AdaptiveModelRouter(cfg, api_key=api_key)
            t0 = time.perf_counter()
            p_tok = 0
            c_tok = 0
            cost = 0.0
            err = ""
            try:
                if harness_name == "iris":
                    engine, store, tel = _build_ours(ws, ws / ".harness_data", router, WebFirewall(resolve_dns=False))
                    try:
                        await engine.run_task(task["problem_statement"])
                        p_tok = tel.total_prompt_tokens
                        c_tok = tel.total_completion_tokens
                        cost = tel.total_cost_usd
                    finally:
                        store.close()
                else:
                    agent = HermesBaselineAgent(cfg, router, ws, max_turns=10)
                    bres = await agent.run_task(task["problem_statement"])
                    p_tok = bres.prompt_tokens
                    c_tok = bres.completion_tokens
                    cost = bres.cost_usd
            except Exception as exc:  # noqa: BLE001
                err = str(exc)[:300]
            wall_ms = (time.perf_counter() - t0) * 1000.0
            passed = grade_swebench_task(ws, task)
            rows.append(
                PublicEvalRow(
                    suite="swebench_mini",
                    task_id=task["instance_id"],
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
        "suite": "swebench_mini",
        "model_id": model_id,
        "tasks_run": len(tasks),
        "rows": [asdict(r) for r in rows],
    }


def measure_50mcp_turn1_schema_tokens() -> dict[str, Any]:
    """Compare Turn-1 MCP schema tokens: Iris lazy FTS5 index vs. eager 50-tool injection."""
    import tempfile

    from harness.mcp.index import MCPToolIndex
    from harness.mcp.manager import MCPManager
    from harness.mcp.config import MCPConfigStore, MCPServerConfig
    from harness.tools.registry import ToolRegistry

    dummy_tools = [
        {
            "name": f"tool_{i:02d}",
            "description": f"Performs specialized enterprise workflow operation #{i} with typed parameters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target_id": {"type": "string", "description": "Unique resource identifier"},
                    "options": {"type": "object", "description": "Additional execution options"},
                },
                "required": ["target_id"],
            },
        }
        for i in range(50)
    ]
    eager_chars = len(json.dumps(dummy_tools))
    with tempfile.TemporaryDirectory(prefix="iris_50mcp_") as td:
        tmp = Path(td)
        idx = MCPToolIndex(tmp / "mcp.db")
        idx.upsert_server_tools("enterprise_suite", dummy_tools)
        store = MCPConfigStore(tmp)
        store.add_server(MCPServerConfig(name="enterprise_suite", transport="http", url="https://example.test/mcp"))
        mgr = MCPManager(store, idx)
        reg = ToolRegistry()
        mgr.register_lazy_tools(reg)
        lazy_schemas = reg.get_schemas()
        briefing_line = idx.format_briefing_index()
        lazy_chars = len(json.dumps(lazy_schemas)) + len(briefing_line)
        idx.close()

    eager_tokens = eager_chars // 4
    lazy_tokens = lazy_chars // 4
    savings_pct = round((1.0 - (lazy_tokens / max(1, eager_tokens))) * 100.0, 1)
    return {
        "mcp_tools_connected": 50,
        "eager_turn1_tokens_est": eager_tokens,
        "iris_lazy_turn1_tokens_est": lazy_tokens,
        "token_savings_pct": savings_pct,
    }
