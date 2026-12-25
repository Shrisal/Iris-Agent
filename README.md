# Iris Agent

**Iris Agent** is a token-efficient, multi-model AI agent harness with a **Planner + Disposable Executor** loop, **4-Layer Local Knowledge Engine**, **Hermes-compatible CLI & `~/.iris` config**, rich **Terminal UI**, **cross-platform shell support**, and a **multi-platform messaging gateway**.

## Install

### Linux / macOS / WSL2

```bash
curl -fsSL https://raw.githubusercontent.com/Shrisal/Iris-Agent/main/scripts/install.sh | bash
```

### Windows (PowerShell)

```powershell
irm https://raw.githubusercontent.com/Shrisal/Iris-Agent/main/scripts/install.ps1 | iex
```

### From Source

```bash
git clone https://github.com/Shrisal/Iris-Agent.git
cd Iris-Agent
pip install -e ".[dev,tui]"
```

Requires **Python 3.12+**.

## Quickstart

```bash
iris setup                    # Interactive setup wizard (~/.iris/config.yaml + .env)
iris                          # Start interactive TUI (or plain REPL on non-TTY)
iris chat -p "Fix the tests"  # Run a single prompt non-interactively
iris doctor                   # Verify environment, config, API key, and skills
iris import-hermes            # Import compatible config & SKILL.md files from ~/.hermes
```

## Key Features

- **Planner + Disposable Executor Loop:** Splits complex tasks into concise steps with isolated scratchpads and verified receipts to minimize quadratic context growth.
- **4-Layer Local Knowledge Engine (SQLite + FTS5):** Scoped Briefing Cards, Pitfall Ledger, reusable `SKILL.md` playbooks (with compiled tools), and Async Librarian.
- **Workspace X-Ray & Context Folding:** Hot-file preloading, AST signatures, static diagnostics, threshold observation folding, and `/undo` checkpoints.
- **Configurable Budget & Spend Guardrails:** Per-token/request/image price ceilings plus persistent `SpendLedger` circuit breakers for task, daily, monthly, and annual caps.
- **28-Provider Multi-Model Router:** OpenRouter, OpenAI, Anthropic (native Messages API), Google Gemini, DeepSeek, xAI (Grok), Groq, Mistral, Together, Fireworks, Cerebras, NVIDIA NIM, Nous, Hugging Face, Alibaba (Qwen), Z.AI (GLM), Kimi (Moonshot), MiniMax, Perplexity, Novita, Nebius, StepFun, Upstage, Arcee, Vercel AI Gateway, Ollama, LM Studio, and Custom/vLLM — switch anytime via `/model <provider>:<model>` or `iris provider set <name>`.
- **High-Contrast Interactive Terminal UI (`IrisTUI`):** 5 multi-tone color themes (`iris`, `midnight`, `matrix`, `amber`, `mono`), turn dividers, distinct `❯ You` / `◆ Iris` role badges, left accent gutter, colored `├─` tool timelines (`✓ OK` / `✗ FAIL`), framed syntax-highlighted code blocks, command palette (`/palette`), and `!cmd` bang-shell.
- **Cross-Platform Shell & Security:** Native Windows PowerShell and POSIX `bash`/`sh` execution with workspace confinement, secret redaction (`SecretRedactor`), and `WebFirewall` (SSRF, redirect validation, prompt-injection sanitization).
- **Messaging Gateway (`iris gateway`):** Telegram, Slack, Discord, and local HTTP webhook server with isolated per-chat sessions, allowlists, and optional bearer-token auth.

## CLI & Slash Commands

| Command | Description |
| :--- | :--- |
| `iris` / `iris chat` | Interactive chat (TUI in TTY, streaming REPL otherwise) |
| `iris setup` | Interactive setup wizard (`--non-interactive` supported) |
| `iris config [show\|get\|set\|edit\|path\|check]` | Manage `~/.iris/config.yaml` |
| `iris model [id\|auto]` | View or switch the active model |
| `iris sessions [list\|show\|export\|delete]` | Manage saved sessions |
| `iris skills [list\|show\|search\|import-hermes]` | Manage `SKILL.md` playbooks |
| `iris status` / `iris doctor` / `iris usage` | Diagnostics, config check, and token/budget report |
| `iris backup [create\|list\|restore]` | Snapshot or restore `~/.iris` |
| `iris import-hermes` (`migrate`) | Import config & skills from `~/.hermes` |
| `iris gateway [setup\|run\|start\|stop\|status\|send]` | Manage messaging gateway |

See [`docs/COMMANDS.md`](docs/COMMANDS.md), [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md), [`docs/GATEWAY.md`](docs/GATEWAY.md), and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full details.

## Cross-Model Benchmark Results (`v29`)

Head-to-head evaluation against **Hermes Baseline** (flat-history ReAct agent using the exact same models, temperature, sandbox, and tools) across **4 model families** and 6 suites (36 total cells):

| Family | Model | Iris Agent Pass | Hermes Pass | Matched Tok Delta | Ours Tok/Pass | Hermes Tok/Pass | Ours Cost/Pass | Hermes Cost/Pass | Ours Failed Tools | Hermes Failed Tools |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen MoE | `qwen/qwen3-235b-a22b-2507` | **`9/9`** | `6/9` | **`-54.0%`** (9/9) | 12,491 | 40,736 | $0.00141 | $0.00404 | 0 | 11 |
| Meta Llama | `meta-llama/llama-3.3-70b-instruct` | **`7/9`** | `0/9` | **`+136.0%`** (7/9) | 31,010 | N/A | $0.00373 | N/A | 9 | 17 |
| DeepSeek | `deepseek/deepseek-v3.2` | **`9/9`** | `3/9` | **`-7.2%`** (8/9) | 47,667 | 132,625 | $0.00826 | $0.02409 | 16 | 8 |
| Compact 24B-32B | `mistralai/mistral-small-3.2-24b-instruct` | **`9/9`** | `0/9` | **`-38.8%`** (3/9) | 14,136 | N/A | $0.00125 | N/A | 9 | 17 |
| **TOTAL (4 Families)** | **All 4 Models** | **`34/36 (94.4%)`** | **`9/36 (25.0%)`** | **`-10.5%`** (27/36) | **26,050** | **91,992** | **$0.00366** | **$0.01297** | **34** | **53** |

- **`3.53x` better Tokens/Pass** (`26,050` vs. `91,992`)
- **`3.54x` better Cost/Pass** (`$0.00366` vs. `$0.01297`)
- **Three `9/9 (100%)` Clean Sweeps** (`Qwen MoE`, `DeepSeek`, `Compact 24B-32B`)

## Running Tests

```bash
python -m pytest -q
```

## License

[MIT](LICENSE)
