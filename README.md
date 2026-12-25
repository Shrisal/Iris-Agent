# Iris Agent

**Iris Agent** is a token-efficient, multi-model AI agent harness built in Python. It pairs a **Planner + Disposable Executor** loop with a **4-Layer Local Knowledge Engine**, **Workspace X-Ray** context folding, and **configurable budget guardrails** to outperform flat-history agent loops on pass rate, token efficiency, and cost per pass.

## Key Features

- **Planner + Disposable Executor Loop:** Breaks tasks into concise steps, executes each step in a clean scratchpad, and preserves only verified receipts to minimize quadratic context growth.
- **4-Layer Local Knowledge Engine (SQLite + FTS5):**
  - **Scoped Briefing Cards** for fast workspace orientation
  - **Pitfall Ledger** so solved mistakes are never repeated
  - **Reusable Skills** extracted from verified runs (and graduated to compiled tools)
  - **Async Librarian** for cross-round learning
- **Workspace X-Ray & Context Folding:** Preloads hot files, surfaces AST signatures and static diagnostics, folds verbose tool observations, and keeps prompt caches warm.
- **Configurable Budget & Spend Guardrails:** Per-token/request/image price ceilings enforced in the billing firewall plus persistent `SpendLedger` circuit breakers for per-task, daily, monthly, and annual spend caps.
- **Multi-Model Router:** Live OpenRouter catalog discovery, role-based shortlists, retry/backoff with cooldown rotation, SSE streaming, tool-call shim fallback, and optional local Ollama fallback.
- **Security & Secret Hygiene:** Outbound secret redaction keeps API keys out of LLM prompts, tool outputs, logs, and traces. A sandboxed web firewall guards `web_search` and `web_fetch` against SSRF, malicious redirects, and indirect prompt injection.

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

## Installation

Requires **Python 3.12+**.

```bash
git clone https://github.com/Shrisal/Iris-Agent.git
cd Iris-Agent
pip install -e ".[dev]"
```

## Configuration

Create a local `.env` file (ignored by Git) with your OpenRouter API key:

```env
OPENROUTER_API_KEY=your_api_key_here
```

Runtime policies — including price ceilings (`max_input_price_per_million`, `max_output_price_per_million`), spend circuit breakers (`single_task_cap_usd`, `daily_cap_usd`, `monthly_hard_cap_usd`, `annual_budget_usd`), and optional local Ollama fallback (`enable_ollama_fallback`) — are configured in [`harness/config/settings.py`](harness/config/settings.py).

## CLI Usage

```bash
# Start interactive CLI
harness

# Run a single task from the command line
harness "Inspect the test suite and fix failing assertions"
```

Useful interactive commands inside `harness>`:
`/models`, `/model <id|auto>`, `/preflight`, `/budget`, `/usage`, `/context`, `/knowledge`, `/pitfalls`, `/skills`, `/learn`, `/forget`, `/undo`, `/clear`, `/exit`

## Running Tests

```bash
python -m pytest -q
```

## Project Layout

```text
harness/
  cli/         # Interactive CLI & REPL
  config/      # Settings and .env loader
  context/     # X-Ray, folding, checkpoints, session thread, secret redactor
  core/        # Engine, planner, executor, triage, profiles
  knowledge/   # SQLite+FTS5 store, briefing cards, pitfalls, skills, librarian
  router/      # Catalog discovery, billing firewall, pacing, tool shim, Ollama client
  telemetry/   # Token/latency tracker and persistent spend ledger
  tools/       # Core file/shell/edit tools, AST guards, web firewall & web tools
benchmarks/    # Cross-model benchmark matrix & Hermes baseline runner
tests/         # Offline unit test suite
```
