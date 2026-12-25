# Tiered Approvals & Pluggable Sandboxes

Iris Agent `v1.0.0` provides a 4-mode risk-scoring approval engine (`harness/security/approvals.py`) and rootless Docker / WSL2 sandbox command builders (`harness/security/sandbox.py`).

## Approval Modes (`--approval`)

- `auto-safe`: Auto-approves read-only tools and workspace-confined edits (protected by `/undo`); prompts on high-risk shell commands.
- `smart` (default): Scores shell patterns and MCP `readOnlyHint`/`destructiveHint` annotations, prompting only when risk score `>= 50`.
- `manual`: Requires confirmation for every mutating tool call.
- `strict-ci`: Headless deterministic allowlist/blocklist policy loaded from `iris-policy.toml`.

## Sandbox Backends (`--sandbox`)

- `local` (default): Zero-setup native Windows PowerShell / POSIX workspace jail.
- `docker`: Rootless Docker container (`--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--network=none`, single `/workspace` bind mount).
- `wsl2`: Wraps execution inside `wsl.exe --cd <workspace>`.
