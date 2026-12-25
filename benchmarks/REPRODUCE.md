# Reproducing Iris Agent `v0.5.0` Benchmarks

This document provides exact 1-command reproduction steps for all three `v0.5.0` benchmark tracks:

1. **BFCL Multi-Turn Mini (`--track bfcl`)** — 8 deterministic multi-turn coding & data tool-calling tasks (`benchmarks/data/bfcl_mini.json`).
2. **Real `NousResearch/hermes-agent` (`--track real-hermes`)** — Head-to-head against the actual installed `hermes` CLI in *both* `default` mode and `tuned` mode (prompt caching ON + non-coding toolsets disabled).
3. **Local 12GB-VRAM Hardware Track (`--track local-vram`)** — Ollama on local GPU hardware measuring VRAM-resident `num_ctx`, tokens/sec, and pass rate.

## Quickstart

```powershell
# Run all available tracks and export redacted trajectories + SHA-256 manifest
python -m benchmarks.reproduce_v05 --track all --model qwen/qwen3-235b-a22b-2507 --cap-usd 0.15

# Run a single track
python -m benchmarks.reproduce_v05 --track local-vram
python -m benchmarks.reproduce_v05 --track bfcl --bfcl-limit 8
python -m benchmarks.reproduce_v05 --track real-hermes --hermes-bin path/to/hermes
```

## Outputs

- `benchmark_arena/results/SCORECARD_v05.md` — Markdown comparison scorecard
- `benchmark_arena/results/trajectory_v05_*.json` — Secret-redacted raw trajectories
- `benchmark_arena/results/MANIFEST_v05.sha256` — SHA-256 verification digests

## Security & Budget Guarantees

- All trajectories pass through `SecretRedactor` before writing to disk.
- Every cloud API run enforces `SpendLedger` dollar caps (`--cap-usd`).
- All tasks run in isolated temporary directories (`tempfile.TemporaryDirectory`) and separate `HERMES_HOME` folders.
