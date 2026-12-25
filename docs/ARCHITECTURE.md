# Iris Agent Architecture

Iris Agent is designed around one core idea: **token waste and repeated mistakes come from session amnesia and raw tool dumps.**

## Core Layers

1. **Planner + Disposable Executor (`harness/core/`):**
   - `triage.py` routes simple requests directly and complex ones through the `Planner`.
   - Each Executor step runs in an isolated scratchpad and returns a concise verified `StepReceipt`.
2. **4-Layer Local Knowledge Engine (`harness/knowledge/`):**
   - Embedded SQLite + FTS5 store backing **Briefing Cards**, **Pitfall Ledger**, **Skills (`SKILL.md`)**, and the **Async Librarian**.
3. **Context Optimization (`harness/context/`):**
   - Workspace X-Ray with hot-file preloading, AST signature summaries, threshold observation folding, turn checkpoints (`/undo`), rolling `SessionThread`, and `SecretRedactor`.
4. **Model Router & Billing Firewall (`harness/router/`, `harness/telemetry/`):**
   - OpenRouter catalog discovery, role-based shortlists, retry/backoff with cooldown rotation, SSE streaming, tool-call shim fallback, optional local Ollama fallback, and persistent `SpendLedger` budget circuit breakers.
5. **Interfaces (`harness/cli/`, `harness/gateway/`):**
   - Shared `COMMAND_REGISTRY` powering the CLI, rich terminal UI (`IrisTUI`), and multi-platform messaging gateway (Telegram, Slack, Discord, and local HTTP webhook server).
