"""Secret-redacted RL & fine-tuning trajectory exporter (`iris trace export`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor
from harness.knowledge.store import KnowledgeStore


class TraceExporter:
    """Exports verified trajectories & Pitfall failure->fix pairs to SFT/DPO/Atropos JSONL."""

    SUPPORTED_FORMATS = ("openai-sft", "sharegpt", "dpo", "atropos")

    def __init__(self, store: KnowledgeStore, *, redactor: SecretRedactor | None = None) -> None:
        self.store = store
        self.redactor = redactor or DEFAULT_REDACTOR

    def _load_records(self) -> list[dict[str, Any]]:
        with self.store._lock:  # noqa: SLF001
            rows = self.store._conn.execute(  # noqa: SLF001
                "SELECT record_id, kind, scope, title, content, trigger, confidence, hits FROM records ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def export(self, fmt: str, out_path: Path | str) -> dict[str, Any]:
        norm = (fmt or "").strip().lower()
        if norm not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format '{fmt}'. Choose one of {self.SUPPORTED_FORMATS}.")
        records = self._load_records()
        lines: list[str] = []

        for r in records:
            prompt = self.redactor.redact_text(str(r.get("trigger") or r.get("title") or "Task"))
            chosen = self.redactor.redact_text(str(r.get("content") or ""))
            if not chosen:
                continue
            if norm == "openai-sft":
                obj = {
                    "messages": [
                        {"role": "system", "content": "You are Iris Agent."},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": chosen},
                    ]
                }
            elif norm == "sharegpt":
                obj = {
                    "conversations": [
                        {"from": "human", "value": prompt},
                        {"from": "gpt", "value": chosen},
                    ]
                }
            elif norm == "dpo":
                obj = {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": f"Failed attempt for '{r.get('title', 'task')}' (unverified).",
                    "kind": r.get("kind", "card"),
                }
            else:  # atropos
                obj = {
                    "id": r.get("record_id", ""),
                    "prompt": prompt,
                    "completion": chosen,
                    "reward": round(float(r.get("confidence", 0.5)), 4),
                    "metadata": {"kind": r.get("kind"), "scope": r.get("scope"), "hits": r.get("hits", 0)},
                }
            lines.append(json.dumps(obj))

        target = Path(out_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return {"format": norm, "records_exported": len(lines), "out_path": str(target)}
