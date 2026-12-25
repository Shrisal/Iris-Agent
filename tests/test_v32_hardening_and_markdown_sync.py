"""Unit tests for Plan_v32: SQLite WAL concurrency, webhook HMAC, DM pairing, Markdown sync & receipt verifier."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from pathlib import Path

from benchmarks.official_runner import select_deterministic_subset
from benchmarks.verify_receipts import verify_receipts
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.markdown_sync import MarkdownMemoryMirror
from harness.knowledge.store import KnowledgeStore
from harness.security.webhooks import (
    DMPairingStore,
    verify_slack_signature,
    verify_telegram_secret_token,
    verify_whatsapp_signature,
)
from harness.telemetry.spend_ledger import SpendLedger


def test_sqlite_wal_mode_and_concurrent_writes(tmp_path: Path) -> None:
    ledger = SpendLedger(tmp_path / "spend.db")
    mode = ledger._conn.execute("PRAGMA journal_mode").fetchone()[0]  # noqa: SLF001
    assert str(mode).lower() == "wal"

    errors: list[Exception] = []

    def _writer(tid: int) -> None:
        try:
            for i in range(15):
                ledger.record(task_id=f"t{tid}", model_id="m", prompt_tokens=10, completion_tokens=5, cost_usd=0.001)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert abs(ledger.total_spend() - 0.06) < 1e-6
    ledger.close()

    store = KnowledgeStore(tmp_path / "kb.db")
    kmode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]  # noqa: SLF001
    assert str(kmode).lower() == "wal"
    store.close()


def test_webhook_signatures_and_dm_pairing(tmp_path: Path) -> None:
    body = '{"event":"message"}'
    now = 1_700_000_000
    ts = str(now)
    slack_sig = "v0=" + hmac.new(b"sec", f"v0:{ts}:{body}".encode(), hashlib.sha256).hexdigest()
    assert verify_slack_signature("sec", ts, body, slack_sig, now=now) is True
    assert verify_slack_signature("sec", ts, body, slack_sig, now=now + 600) is False
    assert verify_slack_signature("wrong", ts, body, slack_sig, now=now) is False

    wa_sig = "sha256=" + hmac.new(b"wasec", body.encode(), hashlib.sha256).hexdigest()
    assert verify_whatsapp_signature("wasec", body, wa_sig) is True
    assert verify_whatsapp_signature("wasec", body, "sha256=bad") is False

    assert verify_telegram_secret_token("tok123", "tok123") is True
    assert verify_telegram_secret_token("tok123", "nope") is False

    pair = DMPairingStore(tmp_path / "pair.json")
    code = pair.issue_code("telegram", "u42")
    assert len(code) == 6 and pair.is_approved("telegram", "u42") is False
    approved = pair.approve_code(code)
    assert approved == {"platform": "telegram", "user_id": "u42"}
    assert pair.is_approved("telegram", "u42") is True
    assert pair.approve_code(code) is None


def test_bidirectional_markdown_memory_mirror(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "kb.db")
    cards = BriefingCardManager(store, tmp_path / "cards")
    cards.upsert_card(scope="global", title="user_preferences", content="- Prefer concise answers", confidence=0.95)
    cards.upsert_card(scope=f"workspace:{tmp_path.name}", title="arch", content="Uses SQLite WAL", confidence=0.9)

    mirror = MarkdownMemoryMirror(store, cards, tmp_path / ".iris", tmp_path)
    paths = mirror.export_to_markdown()
    assert Path(paths["user_md"]).is_file()
    assert Path(paths["memory_md"]).is_file()
    assert "Prefer concise answers" in Path(paths["user_md"]).read_text(encoding="utf-8")

    # Simulate user hand-editing USER.md with a newer mtime
    time.sleep(0.05)
    Path(paths["user_md"]).write_text("# USER.md\n\n- Always show diffs\n", encoding="utf-8")
    updated = mirror.sync_from_markdown()
    assert "USER.md" in updated
    found = [c.content for c in cards.list_cards() if c.scope == "global" and c.title == "user_preferences"]
    assert found and "Always show diffs" in found[0]
    store.close()


def test_receipt_verifier_and_deterministic_selector(tmp_path: Path) -> None:
    traj = tmp_path / "trajectory_demo.json"
    traj.write_text(json.dumps({"ok": True}), encoding="utf-8")
    digest = hashlib.sha256(traj.read_bytes()).hexdigest()
    (tmp_path / "MANIFEST_demo.sha256").write_text(f"{digest}  trajectory_demo.json\n", encoding="utf-8")
    assert verify_receipts(tmp_path)["ok"] is True

    # Tamper breaks SHA-256 verification
    traj.write_text(json.dumps({"ok": False}), encoding="utf-8")
    assert verify_receipts(tmp_path)["ok"] is False

    items = [{"id": "c"}, {"id": "a"}, {"id": "b"}]
    assert [x["id"] for x in select_deterministic_subset(items, 2, id_key="id")] == ["a", "b"]
