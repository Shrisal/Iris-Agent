# CLI & Slash Commands Reference

## Top-Level CLI Subcommands

| Command | Description |
| :--- | :--- |
| `iris` / `iris chat` | Start interactive session (TUI in TTY, streaming REPL otherwise) |
| `iris chat -p "<prompt>"` | Run a single non-interactive prompt |
| `iris setup` | Interactive setup wizard (also supports `--non-interactive`) |
| `iris config [show\|get\|set\|edit\|path\|check]` | Manage `~/.iris/config.yaml` |
| `iris model [id\|provider:model\|auto]` | View or switch the active model |
| `iris provider [list\|set <p> [m]\|set-key <p> <k>]` | List all 28 providers, switch active provider, or save API key |
| `iris sessions [list\|show\|export\|delete]` | Manage saved sessions |
| `iris skills [list\|show\|search\|import-hermes]` | Manage `SKILL.md` playbooks |
| `iris mcp [list\|add\|remove\|test\|import\|catalog\|install]` | Manage zero-bloat lazy MCP servers & 50-server curated catalog |
| `iris plugin [list\|search\|catalog\|install\|install-skill\|remove\|verify]` | Manage 26 built-in & commit-pinned plugins (`iris-lock.json`) |
| `iris acp [--http] [--port 8790]` | Start Agent Client Protocol (ACP) IDE server (Zed/VS Code/Neovim/JetBrains) |
| `iris ui [--host 127.0.0.1] [--port 8788] [--token ...] [--qr]` | Start zero-Electron responsive local/mobile Web dashboard |
| `iris desktop [--port 8788]` | Open lightweight native OS WebView window wrapping `iris ui` |
| `iris auth [google status\|login\|logout \| set <ENV> <SECRET>]` | Manage Google OAuth/ADC & OS Keychain credentials |
| `iris trace export --format openai-sft\|sharegpt\|dpo\|atropos` | Export secret-redacted RL & fine-tuning JSONL trajectories |
| `iris security-check` | Run `<3s` containment, secret-scrubbing, SSRF & billing self-audit |
| `iris evolve [--draft] [--prune] [--graduate <name>]` | Draft skills, prune stale memory, and graduate `CompiledTool` plugins |
| `iris export-hermes [--dest <dir>]` | Export Iris `SKILL.md` playbooks to Hermes format |
| `iris cron [list\|add\|remove\|run\|tick\|daemon\|install\|uninstall\|history]` | Manage budget-capped natural-language scheduled jobs |
| `iris tools [list]` | List registered tools |
| `iris status` | Show session/model/config summary |
| `iris doctor` (`verify`) `[--tune]` | Verify Python, GPU/VRAM tuning, local servers, config, and API key |
| `iris usage` (`insights`) | Show token usage and budget ledger |
| `iris backup [create\|list\|restore]` | Snapshot or restore `~/.iris` |
| `iris import-hermes` (`migrate`) | Import compatible config and skills from `~/.hermes` |
| `iris gateway [setup\|run\|start\|stop\|status\|send]` | Manage messaging gateway |
| `iris version` | Show Iris Agent version |

## In-Session Slash Commands

Type `/help` (or `/commands`) inside any session to list all commands grouped by category:
- **Session:** `/new`, `/reset`, `/clear`, `/history`, `/save`, `/retry`, `/undo`, `/rollback`, `/title`, `/sessions`, `/resume`, `/branch`, `/fork`, `/worktree`, `/compress`, `/compact`, `/backup`, `/plan`, `/goal`, `/refine`, `/review`, `/queue`, `/stop`, `/pause`
- **Configuration:** `/config`, `/model`, `/models`, `/providers` (`/provider`), `/personality`, `/reasoning`, `/skin`, `/statusbar`, `/timestamps`, `/verbose`, `/yolo`, `/approvals`
- **Tools & Skills:** `/tools`, `/toolsets`, `/skills`, `/mcp`, `/schedule` (`/cron`), `/attach`, `/voice`, `/memory`, `/knowledge`, `/pitfalls`, `/learn`, `/forget`, `/init`, `/reload`
- **Info & Exit:** `/help`, `/palette`, `/status`, `/context`, `/usage`, `/budget`, `/preflight`, `/diff`, `/copy`, `/platforms`, `/version`, `/debug`, `/quit`, `/exit`
- **Bang Shell:** Prefix any command with `!` (e.g., `!git status`) to run it locally in the workspace.
