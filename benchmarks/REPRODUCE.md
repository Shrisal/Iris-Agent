# Reproducing Iris Agent `v1.1.0` Benchmarks

This document provides exact 1-command reproduction steps for all Iris Agent benchmark suites:

1. **SWE-bench Verified Mini (`run_swebench_mini`)** — Standardized bug-resolution tasks with deterministic unit-test verification (`benchmarks/data/swebench_mini.json`).
2. **BFCL Multi-Turn Mini & 50-MCP Scaling (`--track bfcl`)** — Multi-turn coding/data tasks (`benchmarks/data/bfcl_mini.json`) plus Turn-1 schema token scaling at 50 connected MCP tools.
3. **Isolated Python 3.14 Upstream `NousResearch/hermes-agent` (`--track real-hermes`)** — Runs upstream `hermes-agent` via `uv venv --python 3.14` or `docker run python:3.14-slim` (`build_docker_hermes_command` / `provision_uv_python314_hermes`) in both Default and Expert-Tuned modes.
4. **Local Hardware Track (`--track local-vram`)** — Adaptive Ollama/vLLM/llama.cpp GPU profiling across Edge, Workstation, and Server tiers.

## Quickstart

```bash
# Run all available tracks and export redacted trajectories + SHA-256 manifest
python -m benchmarks.reproduce_v05 --track all --model qwen/qwen3-235b-a22b-2507 --cap-usd 0.15

# Run 50-MCP scaling + SWE-bench Mini
python -c "import asyncio, os, tempfile; from pathlib import Path; from benchmarks.public_eval_adapter import measure_50mcp_turn1_schema_tokens, run_swebench_mini; print(measure_50mcp_turn1_schema_tokens()); print(asyncio.run(run_swebench_mini(Path(tempfile.mkdtemp()), model_id='qwen/qwen3-235b-a22b-2507', api_key=os.environ['OPENROUTER_API_KEY'])))"
```

## Security & Budget Guarantees

- All trajectories pass through `SecretRedactor` before writing to disk.
- Every cloud run enforces `SpendLedger` dollar caps (`--cap-usd`).
- All tasks execute in isolated temporary directories and separate `HERMES_HOME` folders.
