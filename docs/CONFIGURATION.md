# Configuration Guide

Iris Agent stores user configuration under `~/.iris/` (override anytime with the `IRIS_HOME` environment variable).

## Files

- `~/.iris/config.yaml` — Main YAML configuration (see [`cli-config.yaml.example`](../cli-config.yaml.example)).
- `~/.iris/.env` — API keys and optional gateway tokens (see [`.env.example`](../.env.example)).
- `~/.iris/sessions/` — Saved conversation sessions.
- `~/.iris/skills/` — User-installed `SKILL.md` playbooks.
- `~/.iris/plans/` — Saved markdown plans from `/plan`.
- `~/.iris/backups/` — Config & state backup snapshots.
- `~/.iris/gateway/` — Gateway PID, state, and log files.

## Common Commands

```bash
iris setup
iris config show
iris config get budget.daily_cap_usd
iris config set budget.daily_cap_usd 0.50
iris config set display.skin midnight
iris config check
iris import-hermes
```
