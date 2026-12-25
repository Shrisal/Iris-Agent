# Zero-Bloat Lazy MCP Client (`iris mcp`)

Iris Agent includes a built-in, zero-dependency **Model Context Protocol (MCP)** client supporting both local **`stdio`** servers and remote **Streamable HTTP / SSE** endpoints.

Unlike agents that inject every MCP tool JSON schema into every prompt (~9,000+ tokens before Turn 1), Iris indexes MCP tool metadata locally in **SQLite FTS5** and mounts schemas **only when needed**:

- **At rest (Turn 1):** `0` MCP tool schema tokens (only a single compact index line like `[MCP Servers: github (18 tools), postgres (9 tools)]`).
- **Auto-mount:** Top matching `mcp:<server>` group(s) are mounted via `<5ms` local FTS5 match against the task.
- **On-demand:** The agent can call `search_mcp_tools(query)` or `load_capability_group("mcp:<server>")` mid-step and receive the newly mounted schemas on the next turn.

## Commands

```bash
iris mcp list                                        # Show configured servers & indexed tool counts
iris mcp add github https://api.githubcopilot.com/mcp # Add HTTP/SSE MCP server
iris mcp add fs npx -y @modelcontextprotocol/server-filesystem .  # Add stdio MCP server
iris mcp test github                                 # Connect, list_tools(), update FTS5 index
iris mcp remove github                               # Remove server & cached tools
iris mcp import                                      # Import from Claude Desktop, Cursor, VS Code & Hermes
iris mcp import --source path/to/config.json         # Import from an explicit config file
```

Inside chat/TUI, use `/mcp [list|add|remove|test|import]`.

## Secret Hygiene

Subprocess `stdio` MCP servers run with a **scrubbed environment** containing only safe OS baseline vars plus variables explicitly listed in `env_allowlist` (`--env-allow MY_VAR`) or `env`. Parent `.env` API keys are never leaked. All MCP tool outputs pass through `SecretRedactor`.
