# Iris Agent

**Iris Agent (`v1.0.0`)** is a token-efficient, multi-model AI agent harness with a **Zero-Bloat Lazy MCP Client**, **Lazy Compact-ARIA Browser Automation**, **IDE `iris acp` Server**, **Local/Mobile `iris ui` Dashboard**, **Budget-Capped Natural-Language `iris cron`**, **12GB-VRAM Local Auto-Tuner (`iris doctor --tune`)**, **Google Auth (`iris auth google`)**, **Tiered Approvals + Docker Sandbox**, **`iris evolve` Skill Graduation**, **Planner + Disposable Executor** loop, **4-Layer Local Knowledge Engine**, and **30 cloud & local providers**.

## Iris Agent vs. `NousResearch/hermes-agent`

| Capability | Iris Agent `v0.5.0` | `NousResearch/hermes-agent` |
| :--- | :--- | :--- |
| **MCP Client (`stdio` + HTTP/SSE)** | **Built-in zero-dep, `0` Turn-1 schema tokens** (SQLite FTS5 lazy index + `iris mcp import`) | Supported (eager tool schemas in prompt) |
| **Browser Automation** | **Lazy Compact-ARIA (`[eN]` refs, `0` Turn-1 tokens)** + 6-category `WebFirewall` | Supported (always-on schema bloat) |
| **IDE Integration (`acp`)** | **`iris acp`** (`stdio` + HTTP) with `iris/xray`, `iris/undo`, `iris/budget`, `iris/model` | `hermes acp` |
| **Scheduled Jobs (`cron`)** | **`iris cron` / `/schedule`** — natural language + **native Windows Task Scheduler** + per-job USD caps | POSIX/WSL2 cron |
| **12GB-VRAM Local AI** | **`iris doctor --tune`** — auto-sets VRAM-safe `num_ctx` (`8K`/`16K`/`32K`), `ollama`/`lmstudio`/`llamacpp`/`vllm` | `64K` context floor |
| **Web / Mobile UI** | **`iris ui`** — zero-Electron responsive dashboard with live chat, `/undo`, Knowledge Studio & `SpendLedger` | Desktop/web apps |
| **Security & Sandbox** | **4-mode Approvals (`auto-safe`/`smart`/`manual`/`strict-ci`) + `--sandbox docker\|wsl2`** | Multi-layer approvals |
| **Self-Evolution** | **`iris evolve`** — drafts, prunes & graduates `SKILL.md` into zero-token **`CompiledTool`** plugins | Prose-only `SKILL.md` |
| **Multimodal & Voice** | **`/attach`** (images/PDF/text) + optional `[voice]` extra (`faster-whisper` / Windows SAPI) | Supported |
| **Google Auth & Subagents** | **`iris auth google`** (API/OAuth/ADC) + lazy `delegate_task` & `execute_code` (`0` Turn-1 tokens) | Supported |
| **Context Efficiency** | Disposable Executor scratchpads + Observation Folding + Workspace X-Ray | Flat growing history (~12K–14K Turn-1 tokens) |
| **Budget Guardrails** | Per-token/request/image `BillingFirewall` + persistent `SpendLedger` caps | Manual monitoring |
| **Undo / Checkpoints** | Built-in `/undo` turn file-diff rollback | Manual git |
| **Providers** | 30 cloud & local providers (OpenRouter, Anthropic, OpenAI, Gemini, Ollama, LM Studio, llama.cpp, vLLM) | Multi-provider |
| **Windows Native Shell** | First-class PowerShell 5.1/7+ support | POSIX/WSL2-oriented |
| **Benchmarks** | Auditable `benchmarks/REPRODUCE.md` + Real-Hermes adapter + BFCL Mini + Local VRAM track | Self-reported |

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

- **Zero-Bloat Lazy MCP Client (`iris mcp`):** Built-in zero-dep `stdio` + Streamable HTTP/SSE client with `iris mcp import` (Claude Desktop, Cursor, VS Code, Hermes configs). Indexes tools locally in SQLite FTS5 (`0` Turn-1 schema tokens when unused) and scrubs parent `.env` secrets automatically. See [`docs/MCP.md`](docs/MCP.md).
- **Lazy Compact-ARIA Browser Automation (`group="browser"`):** Optional `[browser]` extra (`pip install "iris-agent[browser]"`) providing 4 ultra-lean primitives (`browser_open`, `browser_snapshot`, `browser_act`, `browser_screenshot`) with `[eN]` refs, `WebFirewall` SSRF/CAPTCHA protection, and `0` Turn-1 tokens when unused. See [`docs/BROWSER.md`](docs/BROWSER.md).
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
| `iris mcp [list\|add\|remove\|test\|import]` | Manage zero-bloat lazy MCP servers (`stdio` + HTTP/SSE) |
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

### `v0.5.0` Live BFCL Multi-Turn Mini (`benchmarks/REPRODUCE.md`)

Pinned model: `qwen/qwen3-235b-a22b-2507` | Trajectory SHA-256: `fa04e23185e40cace0ddf18e34ca8dbd087e2dcbd1ad4b80a56581385a6fee29`

| Task | Iris Pass | Iris Prompt Tok | Iris Cost | Baseline Pass | Baseline Prompt Tok | Baseline Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bfcl_mt_01_file_fix_verify` | PASS | 6,632 | $0.000538 | PASS | 4,770 | $0.000378 |
| `bfcl_mt_02_clamp_guard` | PASS | 52,650 | $0.004583 | PASS | 15,427 | $0.001272 |
| `bfcl_mt_03_json_filter` | PASS | 14,341 | $0.001313 | PASS | 4,868 | $0.000476 |
| `bfcl_mt_04_string_slug` | PASS | 6,626 | $0.000504 | PASS | 4,783 | $0.000398 |
| **TOTAL (4/4 Tasks)** | **`4/4`** | **80,249** | **$0.006938** | **`4/4`** | **29,848** | **$0.002524** |

> *Note:* In BFCL Mini, Iris runs each follow-up prompt as a separate `engine.run_task()` turn (full X-Ray + verification), whereas the flat baseline concatenates both prompts in one shot. The `real-hermes` (`NousResearch/hermes-agent` v1.1.1) and `local-vram` (RTX 5070 / Ollama) tracks are ready to run via [`benchmarks/REPRODUCE.md`](benchmarks/REPRODUCE.md); live execution was skipped on this host because upstream `hermes-agent` v1.1.1 requires Python `>=3.14` (host has `3.13.5`) and Ollama was offline with no pulled models.

## Running Tests

```bash
python -m pytest -q
```

## License

[MIT](LICENSE)
