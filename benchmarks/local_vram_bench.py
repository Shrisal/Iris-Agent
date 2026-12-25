"""Local GPU/Ollama hardware benchmark track (scale-agnostic telemetry)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from benchmarks.hermes_baseline import HermesBaselineAgent
from benchmarks.run_benchmarks import _build_ours
from harness.config.settings import HarnessConfig
from harness.router.router import AdaptiveModelRouter
from harness.tools.web_firewall import WebFirewall


@dataclass
class GPUProbe:
    available: bool
    name: str = ""
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    error: str = ""


@dataclass
class LocalVRAMRunRow:
    harness_name: str
    model_id: str
    num_ctx: int
    task_id: str
    passed: bool
    prompt_tokens: int
    completion_tokens: int
    wall_ms: float
    tokens_per_sec: float
    vram_before_mb: int
    vram_after_mb: int
    error: str = ""


def probe_gpu() -> GPUProbe:
    """Query NVIDIA GPU name and VRAM via `nvidia-smi`."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return GPUProbe(available=False, error=(proc.stderr or "nvidia-smi returned no GPU").strip())
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return GPUProbe(
            available=True,
            name=parts[0] if parts else "",
            vram_total_mb=int(float(parts[1])) if len(parts) > 1 else 0,
            vram_used_mb=int(float(parts[2])) if len(parts) > 2 else 0,
        )
    except Exception as exc:  # noqa: BLE001
        return GPUProbe(available=False, error=str(exc))


def list_ollama_models(base_url: str = "http://localhost:11434", timeout_sec: float = 4.0) -> list[str]:
    """Return locally pulled Ollama model tags from `/api/tags`."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        return [str(m.get("name")) for m in (data.get("models") or []) if m.get("name")]
    except Exception:  # noqa: BLE001
        return []


def recommended_num_ctx_for_vram(vram_total_mb: int) -> int:
    """Select a VRAM-safe context window so KV cache stays resident on GPU."""
    if vram_total_mb <= 0:
        return 8_192
    if vram_total_mb < 10_000:
        return 8_192
    if vram_total_mb < 18_000:
        return 16_384
    return 32_768


async def run_local_vram_benchmark(
    workspace_root: Path,
    *,
    model_id: str | None = None,
    base_url: str = "http://localhost:11434",
) -> dict[str, Any]:
    """Run Iris Agent (VRAM-safe num_ctx) vs. flat-history baseline on local Ollama."""
    gpu = probe_gpu()
    models = list_ollama_models(base_url=base_url)
    chosen = model_id or (models[0] if models else "")
    rec_ctx = recommended_num_ctx_for_vram(gpu.vram_total_mb)

    report: dict[str, Any] = {
        "gpu": asdict(gpu),
        "recommended_num_ctx": rec_ctx,
        "ollama_models": models,
        "model_tested": chosen,
        "rows": [],
    }
    if not chosen:
        report["status"] = "skipped_no_local_model"
        return report

    # Seed tiny deterministic bugfix workspace
    tasks = [
        {
            "id": "local_math_fix",
            "filename": "calc.py",
            "code": "def add(a: int, b: int) -> int:\n    return a - b\n",
            "prompt": "Fix the bug in calc.py so add(2, 3) returns 5 and verify with python -c.",
            "check": "from calc import add; assert add(2, 3) == 5",
        },
        {
            "id": "local_clamp_fix",
            "filename": "bounds.py",
            "code": "def clamp(x: int, lo: int, hi: int) -> int:\n    return max(lo, x)\n",
            "prompt": "Fix clamp() in bounds.py so values above hi are capped at hi, and verify with python -c.",
            "check": "from bounds import clamp; assert clamp(15, 0, 10) == 10 and clamp(-2, 0, 10) == 0",
        },
    ]

    rows: list[LocalVRAMRunRow] = []
    for task in tasks:
        for harness_name in ("iris", "hermes_baseline"):
            ws = workspace_root / f"{task['id']}_{harness_name}"
            ws.mkdir(parents=True, exist_ok=True)
            (ws / task["filename"]).write_text(task["code"], encoding="utf-8")

            cfg = HarnessConfig(
                workspace_dir=ws,
                active_provider="ollama",
                ollama_base_url=base_url,
                ollama_default_model=chosen,
                preferred_model_id=chosen,
                enable_ollama_fallback=True,
                fold_threshold_tokens=rec_ctx // 2,
                max_executor_turns_per_step=8,
            )
            router = AdaptiveModelRouter(cfg, api_key="")
            v_before = probe_gpu().vram_used_mb
            t0 = time.perf_counter()
            err = ""
            p_tok = 0
            c_tok = 0
            try:
                if harness_name == "iris":
                    engine, store, tel = _build_ours(ws, ws / ".harness_data", router, WebFirewall(resolve_dns=False))
                    try:
                        res = await engine.run_task(task["prompt"])
                        p_tok = tel.total_prompt_tokens
                        c_tok = tel.total_completion_tokens
                        _ = res
                    finally:
                        store.close()
                else:
                    agent = HermesBaselineAgent(cfg, router, ws, max_turns=8)
                    bres = await agent.run_task(task["prompt"])
                    p_tok = bres.prompt_tokens
                    c_tok = bres.completion_tokens
            except Exception as exc:  # noqa: BLE001
                err = str(exc)[:300]
            wall_ms = (time.perf_counter() - t0) * 1000.0
            v_after = probe_gpu().vram_used_mb

            check_proc = subprocess.run(
                ["python", "-c", task["check"]],
                cwd=str(ws),
                capture_output=True,
                text=True,
                check=False,
            )
            passed = check_proc.returncode == 0
            tps = (c_tok / (wall_ms / 1000.0)) if wall_ms > 0 else 0.0
            rows.append(
                LocalVRAMRunRow(
                    harness_name=harness_name,
                    model_id=chosen,
                    num_ctx=rec_ctx,
                    task_id=task["id"],
                    passed=passed,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    wall_ms=round(wall_ms, 1),
                    tokens_per_sec=round(tps, 2),
                    vram_before_mb=v_before,
                    vram_after_mb=v_after,
                    error=err,
                )
            )
    report["status"] = "completed"
    report["rows"] = [asdict(r) for r in rows]
    return report


def format_local_vram_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary table for the local Ollama benchmark track."""
    gpu = report.get("gpu") or {}
    lines = [
        "### Local Hardware Benchmark Track (Ollama)",
        "",
        f"- **GPU:** {gpu.get('name') or 'N/A'} ({gpu.get('vram_total_mb', 0)} MiB VRAM)",
        f"- **Recommended `num_ctx`:** `{report.get('recommended_num_ctx', 8192)}`",
        f"- **Model:** `{report.get('model_tested') or 'none'}` | **Status:** `{report.get('status')}`",
        "",
    ]
    rows = report.get("rows") or []
    if not rows:
        lines.append("_No local Ollama runs executed (pull a model e.g. `ollama pull qwen2.5-coder:7b`)._")
        return "\n".join(lines)
    lines.append("| Harness | Task | Pass | Prompt Tok | Compl Tok | Tok/s | Wall (ms) | VRAM (MB) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        lines.append(
            f"| `{r['harness_name']}` | `{r['task_id']}` | {'PASS' if r['passed'] else 'FAIL'} "
            f"| {r['prompt_tokens']:,} | {r['completion_tokens']:,} | {r['tokens_per_sec']:.1f} "
            f"| {r['wall_ms']:.0f} | {r['vram_before_mb']}->{r['vram_after_mb']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="iris_vram_") as td:
        out = asyncio.run(run_local_vram_benchmark(Path(td)))
        print(json.dumps(out, indent=2))
