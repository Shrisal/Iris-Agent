# Component Maturity Matrix

Iris Agent communicates maturity tiers transparently so engineers can adopt core systems confidently while evaluating optional connectors with clear expectations.

| Tier | Components | Status |
| :--- | :--- | :--- |
| **Stable Core** | Planner + Disposable Executor, Observation Folding, Workspace X-Ray, `/undo` checkpoints, SQLite WAL `KnowledgeStore` + FTS5, `SpendLedger` (atomic `BEGIN IMMEDIATE`), `BillingFirewall`, `WebFirewall`, `SecretRedactor`, bidirectional `USER.md`/`MEMORY.md`/`SOUL.md` sync, Lazy MCP Client (`stdio` + HTTP/SSE), `iris security-check` | Tested in 3-OS × 3-Python CI |
| **Verified Built-In Tools & Interfaces** | `iris acp` (IDE server), `iris ui` (zero-Electron Web dashboard + QR), `iris cron` (Windows/macOS/Linux scheduler), `iris plugin` (`iris-lock.json` SHA-256), `iris evolve`, `iris trace export`, `iris doctor --tune`, webhook HMAC + DM pairing | Unit & integration tested |
| **Beta / Optional Connectors** | `[browser]` Playwright ARIA driver, `[voice]` `faster-whisper`, `[cloud-sandbox]` `modal`/`e2b` specs, `ssh` remote wrapper, extended gateway payload builders (`whatsapp`, `signal`, `matrix`, `email`), 50-server MCP catalog recipes | Optional extras / require external creds or runtimes |
