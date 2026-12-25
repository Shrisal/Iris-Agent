"""Cryptographic benchmark receipt & secret-leak verifier (`iris benchmark verify-receipts`)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

_LEAK_RE = re.compile(r"(?:sk-or-v1-[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{32,}|Bearer\s+[A-Za-z0-9._\-]{24,})")


def verify_receipts(results_dir: Path | None = None) -> dict[str, Any]:
    """Verify SHA-256 manifests and confirm zero leaked secrets in committed trajectories."""
    root = Path(results_dir) if results_dir else (Path(__file__).resolve().parent.parent / "benchmark_arena" / "results")
    checked_files = 0
    errors: list[str] = []

    if not root.is_dir():
        return {"ok": True, "checked_files": 0, "errors": [], "note": f"No results dir at {root}"}

    for manifest_path in sorted(root.glob("MANIFEST*.sha256")):
        for raw_line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                errors.append(f"Malformed manifest line in {manifest_path.name}: {line}")
                continue
            expected_hash, fname = parts[0].strip(), parts[1].strip()
            target = root / fname
            if not target.is_file():
                errors.append(f"Missing trajectory file referenced in {manifest_path.name}: {fname}")
                continue
            actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            checked_files += 1
            if actual_hash != expected_hash:
                errors.append(f"SHA-256 mismatch for {fname}: expected {expected_hash[:12]} got {actual_hash[:12]}")

    for jf in sorted(root.glob("trajectory_*.json")):
        text = jf.read_text(encoding="utf-8", errors="replace")
        if _LEAK_RE.search(text):
            errors.append(f"Potential secret detected in {jf.name}")
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {jf.name}: {exc}")

    return {"ok": len(errors) == 0, "checked_files": checked_files, "errors": errors}
