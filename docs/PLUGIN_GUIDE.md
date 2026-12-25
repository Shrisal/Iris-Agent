# Iris Plugin Guide (`iris plugin` & `agentskills.io`)

Iris Agent ships with **26 built-in lazy plugins** indexed in SQLite FTS5 (`0` Turn-1 schema tokens when unused) and supports commit-SHA/SHA-256-pinned third-party plugins via `iris-plugin.toml` + `iris-lock.json`.

## Commands

```bash
iris plugin list                           # List built-in & installed plugins
iris plugin search spotify                 # FTS5 keyword search
iris plugin install ./my-plugin --commit <sha>
iris plugin install-skill ./SKILL.md --commit <sha>
iris plugin verify                         # Verify SHA-256 integrity against iris-lock.json
iris plugin remove <name>
iris mcp catalog                           # Browse 50 curated official MCP server recipes
iris mcp install github                    # 1-command install into ~/.iris/mcp.json
```

## Example `iris-plugin.toml`

```toml
[plugin]
name = "example-tool"
version = "1.0.0"
category = "devops"
description = "Read-only helper plugin"
commit_sha = "abc123"

[permissions]
env_allowlist = ["EXAMPLE_TOKEN"]
allowed_domains = ["api.example.com"]
fs_scope = "workspace"
```
