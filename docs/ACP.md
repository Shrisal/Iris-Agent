# IDE Integration — Agent Client Protocol (`iris acp`)

`iris acp` starts a pure-Python JSON-RPC 2.0 **Agent Client Protocol (`ACP`)** server for **Zed, VS Code, Neovim, and JetBrains** editors.

## Usage

```bash
# Default stdio mode (for IDE ACP host configs)
iris acp --workspace /path/to/repo

# Optional local HTTP JSON-RPC mode (`POST /acp`, `GET /health`)
iris acp --http --host 127.0.0.1 --port 8790
```

## Supported Methods

- `initialize` — Returns `protocolVersion`, `agentInfo`, and `agentCapabilities` (including `irisExtensions`).
- `session/new` — Starts a fresh session ID.
- `session/prompt` — Runs a prompt with streaming `session/update` token & tool-event notifications, returning receipts, `costUsd`, and `promptTokens`.
- `session/cancel` — Interrupts active execution cleanly.

## Iris-Exclusive Extensions

- `iris/xray` — Live Workspace X-Ray snapshot.
- `iris/undo` — 1-click rollback of the previous turn's file edits.
- `iris/budget` — Live `SpendLedger` cost report and active dollar caps.
- `iris/model` — Hot-swap active provider/model (`<provider>:<model>`).
