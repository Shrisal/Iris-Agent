"""Unit tests for Plan_v31 Steps 1, 2, 4 & 5: Remote sandboxes, messaging, QR, RL export, Keychain & security-check."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.public_eval_adapter import measure_50mcp_turn1_schema_tokens
from benchmarks.real_hermes_adapter import build_docker_hermes_command
from harness.cli.main import build_parser
from harness.context.redactor import SecretRedactor
from harness.gateway.platforms.extended import (
    ApprovalPrompt,
    EmailAdapter,
    MatrixAdapter,
    SignalAdapter,
    WhatsAppAdapter,
)
from harness.knowledge.store import KnowledgeStore
from harness.router.local_tuner import compute_tier_and_tuning
from harness.security.audit import AuditLogger, run_security_self_audit
from harness.security.keychain import KeychainStore
from harness.security.sandbox import (
    build_e2b_spec,
    build_modal_spec,
    build_ssh_command,
    parse_ssh_target,
)
from harness.telemetry.trace_export import TraceExporter
from harness.ui.desktop import render_pairing_qr


def test_scale_agnostic_hardware_tiers_and_50mcp_scaling() -> None:
    t_edge, c_edge, _, _ = compute_tier_and_tuning(8_000)
    t_ws, c_ws, _, _ = compute_tier_and_tuning(24_000)
    t_srv, c_srv, _, _ = compute_tier_and_tuning(80_000)
    t_big, c_big, _, _ = compute_tier_and_tuning(192_000)
    assert t_edge == "edge" and c_edge == 8_192
    assert t_ws == "workstation" and c_ws == 32_768
    assert t_srv == "server" and c_srv == 65_536
    assert t_big == "server" and c_big == 131_072

    scaling = measure_50mcp_turn1_schema_tokens()
    assert scaling["mcp_tools_connected"] == 50
    assert scaling["token_savings_pct"] > 90.0

    dcmd = build_docker_hermes_command(Path("."), prompt="hi", model_id="m", mode="tuned")
    assert "python:3.14-slim" in dcmd


def test_remote_sandboxes_and_extended_messaging(tmp_path: Path) -> None:
    info = parse_ssh_target("ssh://alice@devbox:/srv/app")
    assert info["user"] == "alice" and info["host"] == "devbox" and info["remote_path"] == "/srv/app"
    scmd = build_ssh_command("ssh://alice@devbox:/srv/app", "pytest -q")
    assert scmd[0] == "ssh" and "alice@devbox" in scmd

    assert build_modal_spec(tmp_path, "pytest")["backend"] == "modal"
    assert build_e2b_spec(tmp_path, "pytest")["backend"] == "e2b"

    wa = WhatsAppAdapter().build_send_payload("+15551234567", "hello")
    assert wa["messaging_product"] == "whatsapp"
    sig = SignalAdapter(account="+1555").build_rpc_payload("+1666", "hi")
    assert sig["method"] == "send"
    mx = MatrixAdapter().build_send_payload("hi")
    assert mx["msgtype"] == "m.text"
    em = EmailAdapter(address="iris@example.com").build_message_dict("u@x.com", "sub", "body")
    assert em["to"] == "u@x.com"
    prompt_txt = ApprovalPrompt("r1", "rm file", "high").render_text()
    assert "/approve r1" in prompt_txt and "/deny r1" in prompt_txt


def test_qr_pairing_and_trace_exporter_all_formats(tmp_path: Path) -> None:
    qr = render_pairing_qr("http://127.0.0.1:8788/?token=abc")
    assert "Mobile / LAN Pairing" in qr and "http://127.0.0.1:8788/" in qr

    redactor = SecretRedactor()
    redactor.register("super-secret-token")
    store = KnowledgeStore(tmp_path / "kb.db", redactor=redactor)
    store.upsert(record_id="p1", kind="pitfall", scope="global", title="Fix CSV", content="Use encoding utf-8 super-secret-token", trigger="csv error", confidence=0.9)
    exp = TraceExporter(store, redactor=redactor)

    for fmt in ("openai-sft", "sharegpt", "dpo", "atropos"):
        out = tmp_path / f"out_{fmt}.jsonl"
        res = exp.export(fmt, out)
        assert res["records_exported"] == 1
        text = out.read_text(encoding="utf-8")
        assert "super-secret-token" not in text
        obj = json.loads(text.strip())
        assert obj
    store.close()


def test_keychain_audit_and_security_self_audit(tmp_path: Path) -> None:
    ks = KeychainStore(tmp_path / ".env")
    res = ks.set_secret("DEMO_API_KEY", "demo-value-123456")
    assert res["name"] == "DEMO_API_KEY"

    log = AuditLogger(tmp_path / "audit.jsonl")
    log.record("tool_exec", {"tool": "read_files", "secret": "sk-or-v1-123456789012345678901234"})
    entries = log.tail(5)
    assert len(entries) == 1 and "123456789012345678901234" not in json.dumps(entries[0])

    audit = run_security_self_audit(tmp_path)
    assert audit["ok"] is True and audit["passed"] == 5 and audit["total"] == 5

    p = build_parser()
    assert p.parse_args(["chat", "--budget", "unlimited"]).budget == "unlimited"
    assert p.parse_args(["plugin", "list"]).command == "plugin"
    assert p.parse_args(["security-check"]).command == "security-check"
    assert p.parse_args(["trace", "export", "--format", "dpo"]).trace_fmt == "dpo"
