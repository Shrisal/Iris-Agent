# Iris Agent

[![CI](https://github.com/Shrisal/Iris-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Shrisal/Iris-Agent/actions/workflows/ci.yml)
[![Security Audit](https://github.com/Shrisal/Iris-Agent/actions/workflows/security.yml/badge.svg)](https://github.com/Shrisal/Iris-Agent/actions/workflows/security.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **A fast, self-evolving, cross-platform AI agent platform for Linux, macOS, Windows, Docker, and Cloud** — combining full MCP, browser automation, IDE (`ACP`), messaging gateways, commit-pinned plugins, and remote sandboxes with **0-token lazy tool virtualization**, **verified `/undo` safety**, and **deterministic cost & security firewalls**.

## Install

```bash
# Universal (Linux / macOS / Windows)
uv tool install iris-agent
# or: pipx install iris-agent

# Docker
docker run -it -v "$PWD:/workspace" ghcr.io/shrisal/iris-agent

# From source (single core dependency: httpx)
git clone https://github.com/Shrisal/Iris-Agent.git
cd Iris-Agent
pip install -e ".[dev,tui]"
```

Native platform scripts: [Linux/macOS (`scripts/install.sh`)](scripts/install.sh) · [Windows PowerShell (`scripts/install.ps1`)](scripts/install.ps1). Requires **Python 3.12+** (`3.12`, `3.13`, `3.14`).

## Quickstart

```bash
iris setup                    # Interactive setup wizard (~/.iris/config.yaml + .env)
iris                          # Start interactive TUI (or plain REPL on non-TTY)
iris chat --budget unlimited  # Run with lifted caps for speed-first teams
iris doctor --tune            # Scale-agnostic profiler (Edge -> Workstation -> Server -> Cloud)
iris security-check           # <3s live containment, secret-scrubbing, SSRF & billing audit
iris plugin list              # 26 built-in lazy plugins (commit/SHA-256 lockfile support)
iris mcp catalog              # 50 curated official MCP server recipes
iris ui --qr                  # Zero-Electron responsive Web/mobile dashboard + QR pairing
```

## Platform Comparison

| Capability | Iris Agent `v1.1.0` | `NousResearch/hermes-agent` |
| :--- | :--- | :--- |
| **MCP Client (`stdio` + HTTP/SSE)** | **Built-in zero-dep, `97.5%` fewer Turn-1 tokens** (FTS5 lazy index + 50-server catalog + `iris mcp import`) | Eager schemas in prompt |
| **Plugin & Skill Ecosystem** | **26 built-in lazy plugins** (incl. `home-assistant`, `spotify`, `github`, `notion`) + `iris-lock.json` SHA-256 pinning + `agentskills.io` | Commit-pinned plugins + skills |
| **Browser Automation** | **Lazy Compact-ARIA (`[eN]` refs, `0` Turn-1 tokens)** + 6-category `WebFirewall` | Always-on browser schemas |
| **IDE / Web / Desktop** | **`iris acp`**, zero-Electron **`iris ui --qr`**, **`iris desktop`** native WebView | `hermes acp` + Desktop/Web |
| **Scheduled Automations** | **`iris cron` / `/schedule`** — natural language + Windows Task Scheduler / `launchd` / `systemd` + USD caps | POSIX cron |
| **Execution Backends** | **`local` · `docker` · `wsl2` · `ssh` · `modal` · `e2b`** (child env scrubbed) | Local / Docker / SSH / Modal |
| **Messaging Gateways** | **Telegram · Slack · Discord · Webhook · WhatsApp · Signal · Matrix · Email** (with inline Approve/Deny) | Multi-platform |
| **Providers & Hardware** | **30 cloud & local providers** + adaptive `iris doctor --tune` (Edge `8K` -> Server `128K` -> Cloud `2M` + `--budget unlimited`) | Multi-provider (`64K` floor) |
| **Self-Evolution** | **`iris evolve`** — drafts, prunes & graduates `SKILL.md` into zero-token **`CompiledTool`** plugins | Prose `SKILL.md` refinement |
| **RL / Fine-Tuning Export** | **`iris trace export`** — `openai-sft`, `sharegpt`, `dpo` (Pitfall failure→fix pairs), `atropos` | Trajectory export |
| **Security & Trust** | **OS Keychain (`iris auth set`)**, 4-mode Approvals, append-only `audit.jsonl`, **`iris security-check`**, `/undo` rollback | Multi-layer approvals |

## Live Benchmarks (`v1.1.0`)

### 1. 50-Tool MCP Lazy Virtualization Scaling

| Metric | Eager 50-Tool Injection | Iris Lazy FTS5 Index | Reduction |
| :--- | :---: | :---: | :---: |
| Turn-1 MCP Schema Tokens (est.) | `4,385` | **`110`** | **`-97.5%`** |

### 2. SWE-bench Verified Mini (`qwen/qwen3-235b-a22b-2507`)

| Task | Iris Pass | Iris Wall (ms) | Iris Cost | Vanilla ReAct Pass | Vanilla Wall (ms) | Vanilla Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `iris-mini__parser-001` | PASS | 4,895 | $0.000667 | PASS | 4,288 | $0.000500 |
| `iris-mini__pagination-002` | PASS | 4,054 | $0.000404 | PASS | 8,146 | $0.000451 |
| `iris-mini__retry-003` | PASS | 5,624 | $0.000476 | PASS | 9,289 | $0.000617 |
| **TOTAL** | **`3/3`** | **`14,572 ms`** (**`1.49x` faster**) | **`$0.001547`** | **`3/3`** | `21,723 ms` | `$0.001568` |

### 3. BFCL Multi-Turn Mini (`qwen/qwen3-235b-a22b-2507`)

| Task | Iris Pass | Iris Cost | Vanilla ReAct Control Pass | Control Cost |
| :--- | :---: | :---: | :---: | :---: |
| `bfcl_mt_01_file_fix_verify` | PASS | $0.000538 | PASS | $0.000378 |
| `bfcl_mt_02_clamp_guard` | PASS | $0.004583 | PASS | $0.001272 |
| `bfcl_mt_03_json_filter` | PASS | $0.001313 | PASS | $0.000476 |
| `bfcl_mt_04_string_slug` | PASS | $0.000504 | PASS | $0.000398 |
| **TOTAL (4/4 Tasks)** | **`4/4`** | **$0.006938** | **`4/4`** | **$0.002524** |

Trajectory SHA-256: `fa04e23185e40cace0ddf18e34ca8dbd087e2dcbd1ad4b80a56581385a6fee29`.

### 4. Cross-Model Suite Matrix (4 Model Families, 36 Cells)

| Family | Model | Iris Agent Pass | Vanilla ReAct Control Pass | Ours Tok/Pass | Control Tok/Pass | Ours Cost/Pass | Control Cost/Pass |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen MoE | `qwen/qwen3-235b-a22b-2507` | **`9/9`** | `6/9` | 12,491 | 40,736 | $0.00141 | $0.00404 |
| Meta Llama | `meta-llama/llama-3.3-70b-instruct` | **`7/9`** | `0/9` | 31,010 | N/A | $0.00373 | N/A |
| DeepSeek | `deepseek/deepseek-v3.2` | **`9/9`** | `3/9` | 47,667 | 132,625 | $0.00826 | $0.02409 |
| Compact 24B-32B | `mistralai/mistral-small-3.2-24b-instruct` | **`9/9`** | `0/9` | 14,136 | N/A | $0.00125 | N/A |
| **TOTAL (4 Families)** | **All 4 Models** | **`34/36 (94.4%)`** | **`9/36 (25.0%)`** | **26,050** | **91,992** | **$0.00366** | **$0.01297** |

See [`benchmarks/REPRODUCE.md`](benchmarks/REPRODUCE.md) for 1-command reproduction including isolated Python 3.14 upstream `NousResearch/hermes-agent` adapters (`uv venv --python 3.14` and `python:3.14-slim` Docker).

## Documentation

- [`docs/COMMANDS.md`](docs/COMMANDS.md) · [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- [`docs/MCP.md`](docs/MCP.md) · [`docs/PLUGIN_GUIDE.md`](docs/PLUGIN_GUIDE.md) · [`docs/BROWSER.md`](docs/BROWSER.md)
- [`docs/ACP.md`](docs/ACP.md) · [`docs/UI.md`](docs/UI.md) · [`docs/CRON.md`](docs/CRON.md) · [`docs/GATEWAY.md`](docs/GATEWAY.md)
- [`docs/SECURITY_SANDBOX.md`](docs/SECURITY_SANDBOX.md) · [`docs/EVOLVE.md`](docs/EVOLVE.md) · [`SECURITY.md`](SECURITY.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)

## Running Tests

```bash
python -m pytest -q
iris security-check
```

## License

[MIT](LICENSE)
