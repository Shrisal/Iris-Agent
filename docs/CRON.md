# Budget-Capped Natural-Language Cron (`iris cron` / `/schedule`)

Iris Agent includes a SQLite-backed scheduler supporting both standard **5-field cron expressions** and **natural-language schedules**, with **native OS integration** (including **Windows Task Scheduler** — no WSL2 required) and hard per-job **`SpendLedger` dollar caps**.

## Examples

```bash
iris cron add morning-audit --schedule "every weekday at 8:30am" --prompt "Summarize overnight git log" --max-usd 0.03
iris cron add health-check --schedule "every 15 minutes" --prompt "Run pytest -q and report failures" --delivery webhook --target https://example.com/hook
iris cron add reminder --schedule "in 45 minutes" --prompt "Remind me to check the deployment"
iris cron list
iris cron run morning-audit
iris cron history
iris cron install --dry-run    # Preview Windows Task Scheduler / launchd / systemd command
iris cron install              # Register OS background trigger
```

Inside chat/TUI, use `/schedule` (alias `/cron`):

```text
/schedule list
/schedule add daily-check "daily at 9am" "Check git status"
/schedule run daily-check
/schedule history
```
