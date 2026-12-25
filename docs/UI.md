# Local Web & Mobile Dashboard (`iris ui`)

Zero-Electron, zero-dependency responsive web dashboard for desktop and mobile browsers (works over `localhost`, LAN, or Tailscale).

```bash
# Localhost only (default)
iris ui --port 8788

# LAN / Tailscale mobile access with token auth
iris ui --host 0.0.0.0 --port 8788 --token your-secret-token
```

## Features

- Live chat & tool timeline
- 1-click `/undo` turn checkpoint revert
- 4-Layer Knowledge Studio (Briefing Cards, Pitfalls, `SKILL.md` playbooks)
- Real-time `SpendLedger` budget report & model hot-swap
- Connected MCP server & Cron job overview
