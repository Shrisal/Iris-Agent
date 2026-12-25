"""4-mode tiered approval engine (`auto-safe`, `smart`, `manual`, `strict-ci`)."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_APPROVAL_MODES = ("auto-safe", "smart", "manual", "strict-ci")

_HIGH_RISK_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\brm\s+-rf\b", "recursive force delete (rm -rf)"),
    (r"\bremove-item\b.*-recurse", "recursive delete (Remove-Item -Recurse)"),
    (r"\bgit\s+push\b.*--force|\bgit\s+push\b.*\s-f\b", "force git push"),
    (r"\bcurl\b[^|\n]*\|\s*(?:sh|bash)\b", "piped remote script execution"),
    (r"\bchmod\s+777\b", "world-writable permissions (chmod 777)"),
    (r"\bdrop\s+table\b|\btruncate\s+table\b", "destructive SQL operation"),
)
_MED_RISK_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bpip(?:3)?\s+install\b|\bnpm\s+install\b|\bwinget\s+install\b", "package installation"),
    (r"\bgit\s+reset\s+--hard\b|\bgit\s+clean\s+-fd\b", "destructive git reset/clean"),
    (r"\bdel\s+/[sq]\b", "batch file deletion"),
)


@dataclass(frozen=True)
class RiskAssessment:
    score: int  # 0 (safe) .. 100 (critical)
    level: str  # "low" | "medium" | "high"
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ApprovalDecision:
    allowed: bool
    requires_prompt: bool
    reason: str
    assessment: RiskAssessment


def assess_risk(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    read_only: bool = False,
    mcp_annotations: dict[str, Any] | None = None,
) -> RiskAssessment:
    """Score tool/command risk heuristically from AST/regex patterns and MCP hints."""
    args = arguments or {}
    reasons: list[str] = []
    score = 0

    if read_only or (mcp_annotations and mcp_annotations.get("readOnlyHint")):
        return RiskAssessment(score=0, level="low", reasons=["read-only tool"])

    if mcp_annotations and mcp_annotations.get("destructiveHint"):
        score = max(score, 80)
        reasons.append("MCP destructiveHint=true")

    if tool_name in ("write_file", "edit_file"):
        score = max(score, 25)
        reasons.append("workspace file mutation")
    elif tool_name in ("run_command", "execute_code"):
        cmd_text = ""
        if "commands" in args and isinstance(args["commands"], list):
            cmd_text = "\n".join(str(c) for c in args["commands"])
        else:
            cmd_text = str(args.get("command") or args.get("code") or "")
        for pat, label in _HIGH_RISK_PATTERNS:
            if re.search(pat, cmd_text, re.IGNORECASE):
                score = max(score, 85)
                reasons.append(label)
        for pat, label in _MED_RISK_PATTERNS:
            if re.search(pat, cmd_text, re.IGNORECASE):
                score = max(score, 55)
                reasons.append(label)
        if score == 0:
            score = 30
            reasons.append("shell/code execution")
    else:
        score = max(score, 35)
        reasons.append("mutating or external tool")

    level = "high" if score >= 70 else "medium" if score >= 45 else "low"
    return RiskAssessment(score=score, level=level, reasons=reasons)


class ApprovalEngine:
    """Evaluates whether a tool call executes automatically, prompts, or is blocked."""

    def __init__(self, mode: str = "smart", *, policy_path: Path | None = None) -> None:
        norm = (mode or "smart").strip().lower()
        alias_map = {"normal": "smart", "strict": "manual", "yolo": "auto-safe"}
        norm = alias_map.get(norm, norm)
        self.mode = norm if norm in VALID_APPROVAL_MODES else "smart"
        self.allowlist: set[str] = set()
        self.blocklist: set[str] = set()
        if policy_path is not None and Path(policy_path).is_file():
            self._load_policy(Path(policy_path))

    def _load_policy(self, path: Path) -> None:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        sec = data.get("policy") if isinstance(data.get("policy"), dict) else data
        if isinstance(sec.get("allow"), list):
            self.allowlist = {str(x) for x in sec["allow"]}
        if isinstance(sec.get("block"), list):
            self.blocklist = {str(x) for x in sec["block"]}

    def evaluate(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        read_only: bool = False,
        mcp_annotations: dict[str, Any] | None = None,
    ) -> ApprovalDecision:
        risk = assess_risk(tool_name, arguments, read_only=read_only, mcp_annotations=mcp_annotations)

        if self.mode == "strict-ci":
            if tool_name in self.blocklist or risk.level == "high":
                return ApprovalDecision(False, False, f"Blocked by strict-ci policy ({', '.join(risk.reasons)})", risk)
            if self.allowlist and tool_name not in self.allowlist and not read_only:
                return ApprovalDecision(False, False, f"Tool '{tool_name}' not in strict-ci allowlist", risk)
            return ApprovalDecision(True, False, "Allowed by strict-ci policy", risk)

        if self.mode == "manual":
            if read_only:
                return ApprovalDecision(True, False, "Read-only tool auto-approved", risk)
            return ApprovalDecision(False, True, f"Manual confirmation required for '{tool_name}'", risk)

        if self.mode == "auto-safe":
            if risk.level == "high":
                return ApprovalDecision(False, True, f"High-risk operation requires confirmation ({', '.join(risk.reasons)})", risk)
            return ApprovalDecision(True, False, "Auto-approved (workspace-safe)", risk)

        # Default: smart
        if risk.score >= 50:
            return ApprovalDecision(False, True, f"Elevated risk ({risk.score}): {', '.join(risk.reasons)}", risk)
        return ApprovalDecision(True, False, "Low-risk tool auto-approved", risk)
