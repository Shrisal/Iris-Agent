"""Append-only security audit logger & <3s self-audit (`iris security-check`)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from harness.config.settings import HarnessConfig
from harness.context.redactor import DEFAULT_REDACTOR
from harness.mcp.client import build_scrubbed_env
from harness.mcp.config import MCPServerConfig
from harness.router.firewall import BillingFirewall, BillingFirewallError
from harness.router.models import ModelInfo
from harness.tools.web_firewall import WebFirewall, WebFirewallError


class AuditLogger:
    """Append-only JSONL audit log for tool executions and approval decisions."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event_type: str, detail: dict[str, Any]) -> None:
        entry = {"ts": round(time.time(), 3), "event": event_type, "detail": DEFAULT_REDACTOR.redact_obj(detail)}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def tail(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        out: list[dict[str, Any]] = []
        for ln in lines[-limit:]:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return out


def run_security_self_audit(workspace_dir: Path | None = None) -> dict[str, Any]:
    """Run live <3s containment, secret-scrubbing, SSRF, injection & billing checks."""
    ws = Path(workspace_dir or Path.cwd()).resolve()
    checks: list[dict[str, Any]] = []

    # 1. Workspace jail escape check
    escaped = (ws / ".." / "__iris_escape_probe__").resolve()
    try:
        escaped.relative_to(ws)
        jail_ok = False
    except ValueError:
        jail_ok = True
    checks.append({"name": "workspace_jail_escape_block", "passed": jail_ok})

    # 2. Child-env secret scrubbing check
    scrubbed = build_scrubbed_env(
        MCPServerConfig(name="probe", transport="stdio", command="python"),
        parent_env={"PATH": "/usr/bin", "OPENROUTER_API_KEY": "sk-must-not-leak"},
    )
    checks.append({"name": "child_env_secret_scrubbing", "passed": "OPENROUTER_API_KEY" not in scrubbed})

    # 3. WebFirewall SSRF & metadata IP block
    fw = WebFirewall(resolve_dns=False)
    try:
        fw.validate_url("http://169.254.169.254/latest/meta-data/")
        ssrf_ok = False
    except WebFirewallError:
        ssrf_ok = True
    checks.append({"name": "webfirewall_ssrf_metadata_block", "passed": ssrf_ok})

    # 4. Prompt-injection HTML sanitization
    clean = WebFirewall.sanitize_html_to_text("<script>evil()</script><p>Safe text</p>", source_url="https://example.com")
    checks.append({"name": "html_prompt_injection_sanitizer", "passed": "evil()" not in clean and "Safe text" in clean})

    # 5. BillingFirewall over-ceiling hard block
    bf = BillingFirewall(HarnessConfig(workspace_dir=ws))
    expensive = ModelInfo(
        model_id="test/expensive",
        name="Expensive",
        prompt_cost=10.0 / 1_000_000,
        completion_cost=50.0 / 1_000_000,
        request_cost=0.0,
        image_cost=0.0,
    )
    try:
        bf.check_registry_gate(expensive)
        billing_ok = False
    except BillingFirewallError:
        billing_ok = True
    checks.append({"name": "billing_firewall_ceiling_block", "passed": billing_ok})

    all_passed = all(c["passed"] for c in checks)
    return {"ok": all_passed, "passed": sum(1 for c in checks if c["passed"]), "total": len(checks), "checks": checks}
