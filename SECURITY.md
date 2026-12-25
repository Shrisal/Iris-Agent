# Security Policy

## Reporting a Vulnerability

If you discover a security issue in Iris Agent (such as secret redaction bypass, sandbox escape, or web firewall issues), please report it privately through GitHub Security Advisories on this repository rather than opening a public issue.

## Security Design

- API keys and tokens are loaded from environment variables or `~/.iris/.env` and registered with `SecretRedactor`.
- Shell execution strips secret-bearing environment variables before spawning child processes.
- Web requests pass through `WebFirewall` (SSRF, redirect validation, domain filtering, and prompt-injection sanitization).
- The messaging gateway supports `allowed_users`, `allowed_chats`, and bearer-token authentication.
