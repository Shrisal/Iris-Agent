# Iris Agent

[![CI](https://github.com/Shrisal/Iris-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Shrisal/Iris-Agent/actions/workflows/ci.yml)
[![Security Audit](https://github.com/Shrisal/Iris-Agent/actions/workflows/security.yml/badge.svg)](https://github.com/Shrisal/Iris-Agent/actions/workflows/security.yml)
[![Benchmark Smoke](https://github.com/Shrisal/Iris-Agent/actions/workflows/benchmark-smoke.yml/badge.svg)](https://github.com/Shrisal/Iris-Agent/actions/workflows/benchmark-smoke.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Iris Agent (`v1.2.0`)** is a fast, pure-Python AI agent harness engineered around three core principles:

1. **Zero-Token Lazy MCP & Tool Virtualization** — Connect 50+ MCP tools and plugins in local SQLite FTS5 (`WAL` mode) at **`~110` Turn-1 tokens instead of `4,385+` eager schema tokens (`-97.5%`)**.
2. **Deterministic Spend & Security Firewalls** — Atomic `BEGIN IMMEDIATE` `SpendLedger` budget caps, byte-exact `/undo` turn checkpoints, 6-category `WebFirewall`, SHA-256 plugin lockfiles (`iris-lock.json`), OS Keychain storage, and webhook HMAC + DM-pairing security.
3. **Pure-Python Single-Dependency Core (`httpx`)** — Runs natively across **Linux, macOS, Windows, Docker, and Cloud** on Python **`3.12`, `3.13`, and `3.14`** with zero Node or Electron runtime required.

## 10-Second Quickstart

```bash
# Run the live <3s containment, secret-scrubbing, SSRF & billing self-audit cold
uvx --from git+https://github.com/Shrisal/Iris-Agent iris security-check

# Or install persistently
pipx install iris-agent      # or: uv tool install iris-agent
iris setup                   # Configure provider & optional budget caps
iris                         # Launch interactive TUI (or REPL on non-TTY)
iris ui --qr                 # Zero-Electron responsive Web/mobile dashboard + QR pairing
iris doctor --tune           # Adaptive Edge -> Workstation -> Server -> Cloud profiler
```

## 1-Click Cloud Self-Hosting (Docker / Fly.io)

```bash
# Docker Compose (non-root container + persistent volume + healthcheck)
docker compose up -d

# Fly.io
fly launch --copy-config
```

## Component Maturity Matrix

See [`docs/MATURITY.md`](docs/MATURITY.md) for full details:

- **Stable Core (3-OS × 3-Python CI):** Planner + Disposable Executor, Observation Folding, `/undo` checkpoints, SQLite `WAL` `KnowledgeStore` + FTS5, atomic `SpendLedger`, `BillingFirewall`, `WebFirewall`, bidirectional `USER.md`/`MEMORY.md`/`SOUL.md` sync, Lazy MCP Client (`stdio` + HTTP/SSE), `iris security-check`.
- **Verified Built-In Tools & Interfaces:** `iris acp`, `iris ui --qr`, `iris cron`, `iris plugin` (`iris-lock.json`), `iris evolve`, `iris trace export`, `iris doctor --tune`, webhook HMAC + DM pairing.
- **Beta / Optional Connectors:** `[browser]` Playwright ARIA driver, `[voice]` `faster-whisper`, `[cloud-sandbox]` `modal`/`e2b` specs, `ssh` wrapper, extended gateway payload builders (`whatsapp`, `signal`, `matrix`, `email`), 50-server MCP catalog recipes.

## Reproducible Benchmarks

All benchmark receipts are machine-verified in CI via `iris benchmark verify-receipts` (`.github/workflows/benchmark-smoke.yml`).

### 1. 50-Tool MCP Lazy Virtualization Scaling (CI-Verified)

| Metric | Eager 50-Tool Schema Injection | Iris Lazy FTS5 Index | Reduction |
| :--- | :---: | :---: | :---: |
| Turn-1 MCP Schema Tokens (est.) | `4,385` | **`110`** | **`-97.5%`** |

### 2. Cross-Model Harness Architecture Ablation (4 Families, 36 Cells)

Head-to-head comparison of **Iris Agent** vs. a **Vanilla Flat-History ReAct Control** (same pinned model, temperature, sandbox, and tools):

| Family | Model | Iris Agent Pass | Vanilla ReAct Control Pass | Ours Tok/Pass | Control Tok/Pass | Ours Cost/Pass | Control Cost/Pass |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen MoE | `qwen/qwen3-235b-a22b-2507` | **`9/9`** | `6/9` | 12,491 | 40,736 | $0.00141 | $0.00404 |
| Meta Llama | `meta-llama/llama-3.3-70b-instruct` | **`7/9`** | `0/9` | 31,010 | N/A | $0.00373 | N/A |
| DeepSeek | `deepseek/deepseek-v3.2` | **`9/9`** | `3/9` | 47,667 | 132,625 | $0.00826 | $0.02409 |
| Compact 24B-32B | `mistralai/mistral-small-3.2-24b-instruct` | **`9/9`** | `0/9` | 14,136 | N/A | $0.00125 | N/A |
| **TOTAL (4 Families)** | **All 4 Models** | **`34/36 (94.4%)`** | **`9/36 (25.0%)`** | **26,050** | **91,992** | **$0.00366** | **$0.01297** |

> *Upstream `NousResearch/hermes-agent` & Official Dataset Runner:* Use [`benchmarks/official_runner.py`](benchmarks/official_runner.py) (deterministic alphabetical first-N selection for `princeton-nlp/SWE-bench_Verified` `N=25` and `gorilla-llm/Berkeley-Function-Calling-Leaderboard` `N=40`) and [`benchmarks/REPRODUCE.md`](benchmarks/REPRODUCE.md) for isolated Python 3.14 Docker/uv runs against commit-pinned upstream `hermes-agent`.

## Migrating From Hermes

```bash
iris import-hermes            # Import compatible config & SKILL.md playbooks from ~/.hermes
iris mcp import               # Import MCP configs from Claude Desktop, Cursor, VS Code & Hermes
```

Bidirectional plain-Markdown memory files (`~/.iris/USER.md`, `~/.iris/SOUL.md`, `.iris/MEMORY.md`) sync seamlessly with SQLite FTS5 via `MarkdownMemoryMirror`.

## Documentation

- [`docs/COMMANDS.md`](docs/COMMANDS.md) · [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/MATURITY.md`](docs/MATURITY.md)
- [`docs/MCP.md`](docs/MCP.md) · [`docs/PLUGIN_GUIDE.md`](docs/PLUGIN_GUIDE.md) · [`docs/BROWSER.md`](docs/BROWSER.md)
- [`docs/ACP.md`](docs/ACP.md) · [`docs/UI.md`](docs/UI.md) · [`docs/CRON.md`](docs/CRON.md) · [`docs/GATEWAY.md`](docs/GATEWAY.md)
- [`docs/SECURITY_SANDBOX.md`](docs/SECURITY_SANDBOX.md) · [`docs/EVOLVE.md`](docs/EVOLVE.md) · [`SECURITY.md`](SECURITY.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)

## Running Tests

```bash
python -m pytest -q
iris security-check
iris benchmark verify-receipts
```

## License

[MIT](LICENSE)
