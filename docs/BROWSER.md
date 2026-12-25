# Lazy Compact-ARIA Browser Automation

Iris Agent provides optional, firewall-guarded headless browser automation registered under the lazy capability group `browser`:

- **`0` Turn-1 schema tokens** when unused (coding/chat tasks pay zero browser token tax).
- **4 ultra-lean primitives** (~300 schema tokens total when mounted):
  1. `browser_open(url, wait_for="domcontentloaded")` — Validates URLs via `WebFirewall` before navigation AND after redirects, and aborts cleanly on CAPTCHA/anti-bot walls without attempting bypasses.
  2. `browser_snapshot(mode="interactive", max_tokens=1500)` — Extracts compact `[e1]`, `[e2]` interactive ARIA element references + prompt-injection-sanitized text digest cached in `ObservationCache`.
  3. `browser_act(action, ref, text)` — Runs `click`, `fill`, `select`, `press`, or `scroll` on `[eN]`.
  4. `browser_screenshot(path)` — Saves PNG snapshots inside the workspace jail.

## Optional Install

```bash
pip install "iris-agent[browser]"
playwright install chromium
```

## SSRF & Local Dev Safety

By default, `WebFirewall` blocks `localhost`, private LAN IPs, link-local metadata endpoints (`169.254.169.254`), malware hosts, exfil drop sites, URL shorteners, and binary downloads. Pass `allow_localhost_dev=True` to `WebFirewall` / `register_browser_tools` when explicitly testing local dev servers.
