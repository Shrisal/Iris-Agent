"""Single-command reproducible v0.5.0 benchmark runner (`SCORECARD_v05.md` + SHA-256 manifest)."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from benchmarks.local_vram_bench import format_local_vram_markdown, run_local_vram_benchmark
from benchmarks.public_eval_adapter import run_bfcl_mini
from benchmarks.real_hermes_adapter import (
    RealHermesRunner,
    compute_sha256_manifest,
    to_result_dict,
    write_redacted_trajectory,
)
from harness.config.env_loader import load_api_key

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "benchmark_arena" / "results"


def _render_scorecard(
    *,
    model_id: str,
    local_report: dict[str, Any] | None,
    bfcl_report: dict[str, Any] | None,
    hermes_report: dict[str, Any] | None,
    manifest: dict[str, str],
) -> str:
    lines = [
        "# Iris Agent v0.5.0 — Reproducible Benchmark Scorecard",
        "",
        f"**Pinned Cloud Model:** `{model_id}`",
        "",
    ]
    if bfcl_report is not None:
        lines.append("## 1. BFCL Multi-Turn Mini (Public Eval Adapter)")
        lines.append("")
        lines.append("| Task | Harness | Pass | Prompt Tok | Compl Tok | Cost (USD) | Wall (ms) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for r in bfcl_report.get("rows") or []:
            lines.append(
                f"| `{r['task_id']}` | `{r['harness_name']}` | {'PASS' if r['passed'] else 'FAIL'} "
                f"| {r['prompt_tokens']:,} | {r['completion_tokens']:,} | ${r['cost_usd']:.6f} | {r['wall_ms']:.0f} |"
            )
        lines.append("")

    if hermes_report is not None:
        lines.append("## 2. Real `NousResearch/hermes-agent` (Default vs. Expert-Tuned)")
        lines.append("")
        if not hermes_report.get("available"):
            lines.append(f"_Status: {hermes_report.get('note', 'real hermes-agent binary unavailable')}_")
        else:
            lines.append("| Mode | Exit | Prompt Tok | Cached Tok | Compl Tok | Cost (USD) | Wall (ms) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for r in hermes_report.get("runs") or []:
                lines.append(
                    f"| `{r['mode']}` | `{r['exit_code']}` | {r['prompt_tokens']:,} | {r['cached_tokens']:,} "
                    f"| {r['completion_tokens']:,} | ${r['cost_usd']:.6f} | {r['wall_ms']:.0f} |"
                )
        lines.append("")

    if local_report is not None:
        lines.append(format_local_vram_markdown(local_report))
        lines.append("")

    lines.append("## 3. Trajectory SHA-256 Manifest")
    lines.append("")
    if manifest:
        for fname, digest in manifest.items():
            lines.append(f"- `{fname}`: `{digest}`")
    else:
        lines.append("_No trajectory files generated._")
    lines.append("")
    return "\n".join(lines)


async def run_all(args: argparse.Namespace) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    api_key, _src = load_api_key(ROOT)
    model_id = args.model
    local_report: dict[str, Any] | None = None
    bfcl_report: dict[str, Any] | None = None
    hermes_report: dict[str, Any] | None = None
    exported: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="iris_v05_bench_") as td:
        work = Path(td)
        if args.track in ("all", "local-vram"):
            local_report = await run_local_vram_benchmark(work / "local_vram", model_id=args.ollama_model or None)
            p = write_redacted_trajectory(RESULTS_DIR / "trajectory_v05_local_vram.json", local_report)
            exported.append(p)

        if args.track in ("all", "bfcl"):
            if api_key:
                bfcl_report = await run_bfcl_mini(
                    work / "bfcl",
                    model_id=model_id,
                    api_key=api_key,
                    limit=args.bfcl_limit,
                    cap_usd=args.cap_usd,
                )
            else:
                bfcl_report = {"suite": "bfcl_mini", "model_id": model_id, "rows": [], "note": "No API key found."}
            p = write_redacted_trajectory(RESULTS_DIR / "trajectory_v05_bfcl.json", bfcl_report)
            exported.append(p)

        if args.track in ("all", "real-hermes"):
            runner = RealHermesRunner(hermes_bin=args.hermes_bin, api_key=api_key)
            if not runner.is_available or not api_key:
                hermes_report = {
                    "available": runner.is_available,
                    "note": "real hermes-agent binary or API key not available in this environment.",
                    "runs": [],
                }
            else:
                ws = work / "real_hermes_ws"
                ws.mkdir(parents=True, exist_ok=True)
                (ws / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
                prompt = "Fix add() in calc.py so add(2, 3) returns 5 and verify with python -c."
                runs = []
                for mode in ("default", "tuned"):
                    (ws / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
                    res = runner.run_task(prompt=prompt, workspace_dir=ws, model_id=model_id, mode=mode, max_turns=8)
                    runs.append(to_result_dict(res))
                hermes_report = {"available": True, "model_id": model_id, "runs": runs}
            p = write_redacted_trajectory(RESULTS_DIR / "trajectory_v05_real_hermes.json", hermes_report)
            exported.append(p)

    manifest = compute_sha256_manifest(exported)
    manifest_path = RESULTS_DIR / "MANIFEST_v05.sha256"
    manifest_path.write_text(
        "\n".join(f"{digest}  {name}" for name, digest in manifest.items()) + "\n",
        encoding="utf-8",
    )
    scorecard_md = _render_scorecard(
        model_id=model_id,
        local_report=local_report,
        bfcl_report=bfcl_report,
        hermes_report=hermes_report,
        manifest=manifest,
    )
    sc_path = RESULTS_DIR / "SCORECARD_v05.md"
    sc_path.write_text(scorecard_md, encoding="utf-8")
    print(scorecard_md)
    return sc_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproducible Iris Agent v0.5.0 benchmark runner.")
    parser.add_argument("--track", choices=["all", "real-hermes", "local-vram", "bfcl"], default="all")
    parser.add_argument("--model", default="qwen/qwen3-235b-a22b-2507")
    parser.add_argument("--ollama-model", default="")
    parser.add_argument("--hermes-bin", default=None)
    parser.add_argument("--bfcl-limit", type=int, default=4)
    parser.add_argument("--cap-usd", type=float, default=0.10)
    args = parser.parse_args()
    asyncio.run(run_all(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
