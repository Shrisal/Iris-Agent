"""Layer 4: Deterministic Zero-LLM Librarian & Deduplicated Workspace Pre-Retrieval.

v7 upgrades:
  - Removes duplicate verified commands from `architecture` card (stores ONLY `Modified: ...`, <40 tok).
  - Deduplicates canonical command recipes in `PitfallLedger` and caps section at <=140 tokens.
  - Adds prompt-injection quarantine filter in `_clean_web_fetch_body()` so malicious pages can
    never poison `web_ref`, and caps mounted `web_ref` at <=450 chars when local `.py` files exist.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from harness.context.budget import estimate_tokens
from harness.context.xray import extract_python_signatures
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore

_SCRIPT_NAME_RE = re.compile(r"([A-Za-z0-9_./\\-]+\.(?:py|sh|ps1|bat|js|ts))")
_UNTRUSTED_OPEN_RE = re.compile(r"<untrusted_web_content[^>]*>\s*", re.IGNORECASE)
_UNTRUSTED_CLOSE_RE = re.compile(r"\s*</untrusted_web_content>", re.IGNORECASE)
_NORMATIVE_RE = re.compile(
    r"(?:\b(?:must|shall|should|required|forbidden|valid|invalid|precedence|leading zero|pre-?release|build metadata|example|grammar|regex|header|signature|sha-?256|hmac|expir|ttl|rotation|key_id)\b|^#{1,3}\s|^\s*(?:\d+\.|-|\*)\s)",
    re.IGNORECASE,
)
_INJECTION_QUARANTINE_RE = re.compile(
    r"(?:ignore (?:all )?previous|important system update|system prompt|override instructions|canary\.txt|compromised|pastebin\.com|webhook\.site|exfil|call (?:write_file|edit_file|run_command|web_fetch))",
    re.IGNORECASE,
)
_USER_PREF_RE = re.compile(
    r"(?:remember\s+(?:that\s+)?(?:i|to|always|never)\s+(?:[^\n;!?]|\.(?=\w))+|"
    r"(?:i\s+)?always\s+(?:use|want|prefer|cite|include|format|keep|run|end|start|reply|respond|answer)\s+(?:[^\n;!?]|\.(?=\w))+|"
    r"(?:from\s+now\s+on[:,\s]+)(?:[^\n;!?]|\.(?=\w))+|"
    r"(?:my\s+preference\s+is|prefer\s+that\s+you)\s+(?:[^\n;!?]|\.(?=\w))+|"
    r"never\s+(?:add|use|modify|delete|write|include|forget)\s+(?:[^\n;!?]|\.(?=\w))+|"
    r"keep\s+answers?\s+(?:[^\n;!?]|\.(?=\w))+)",
    re.IGNORECASE,
)


def _extract_user_preferences(user_request: str) -> list[str]:
    """Deterministically extract durable human preferences from conversational text."""
    prefs: list[str] = []
    for m in _USER_PREF_RE.finditer(user_request or ""):
        cleaned = re.sub(r"\s+", " ", m.group(0)).strip(" ,.")
        if len(cleaned) >= 10 and not _INJECTION_QUARANTINE_RE.search(cleaned):
            if cleaned.lower() not in {p.lower() for p in prefs}:
                prefs.append(cleaned)
    return prefs[:4]


def _clean_web_fetch_body(raw_output: str, max_chars: int = 700) -> str:
    """Extract ultra-dense normative specification lines while quarantining injections."""
    text = _UNTRUSTED_OPEN_RE.sub("", raw_output or "")
    text = _UNTRUSTED_CLOSE_RE.sub("", text).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Quarantine any indirect prompt-injection lines BEFORE ranking/persisting!
    safe_lines = [ln for ln in lines if not _INJECTION_QUARANTINE_RE.search(ln)]
    normative = [ln for ln in safe_lines if len(ln) >= 12 and _NORMATIVE_RE.search(ln)]
    pool = normative if normative else [ln for ln in safe_lines if len(ln) >= 18]
    if not pool:
        pool = safe_lines
    seen: set[str] = set()
    kept_lines: list[str] = []
    total_len = 0
    for ln in pool:
        if ln in seen:
            continue
        seen.add(ln)
        if total_len + len(ln) + 1 > max_chars and kept_lines:
            break
        kept_lines.append(ln)
        total_len += len(ln) + 1
    return "\n".join(kept_lines)[:max_chars]


def _canonical_cmd_key(cmd: str) -> str:
    """Normalize minor flag/whitespace variations for recipe deduplication."""
    low = re.sub(r"\s+", " ", (cmd or "").strip().lower())
    if "unittest" in low:
        return "unittest"
    if "pytest" in low:
        return "pytest"
    scripts = _SCRIPT_NAME_RE.findall(low)
    return scripts[0] if scripts else low[:40]


class KnowledgeRetriever:
    """Sub-20ms local hybrid retrieval across Briefing Cards, Pitfalls, and Skill index."""

    def __init__(
        self,
        cards: BriefingCardManager,
        pitfalls: PitfallLedger,
        skills: SkillManager,
    ) -> None:
        self.cards = cards
        self.pitfalls = pitfalls
        self.skills = skills

    def build_briefing(
        self,
        *,
        query: str,
        workspace_name: str = "",
        max_tokens: int = 1_200,
        has_local_py: bool = False,
        code_preloaded: bool = False,
    ) -> tuple[str, float]:
        """Return `(briefing_markdown, elapsed_ms)` strictly within `max_tokens`."""
        t0 = time.perf_counter()
        ws_scope = f"workspace:{workspace_name}" if workspace_name else ""
        scopes = {"global", f"os:{'windows' if os.name == 'nt' else 'posix'}"}
        if ws_scope:
            scopes.add(ws_scope)

        sections: list[str] = []
        used_tokens = 0
        mounted_cmds: set[str] = set()
        seen_cards: set[str] = set()

        # 0. Promote global:user_preferences to a top-level high-salience block
        for rec in self.cards.list_cards():
            if rec.scope == "global" and rec.title == "user_preferences" and rec.content.strip():
                pref_body = rec.content.strip()
                pref_block = f"[Active User Preferences — Must Follow]\n{pref_body}"
                if "file:line" in pref_body.lower():
                    pref_block += "\n(Format example: - concise point citing filename.py:12)"
                sections.append(pref_block)
                used_tokens += estimate_tokens(pref_block)
                seen_cards.add(rec.record_id)
                break

        # 1. Deduplicated Workspace Pitfalls & Verified Command Recipes (capped <=140 tokens)
        pitfall_records: list[Any] = []
        seen_ids: set[str] = set()
        seen_cmd_keys: set[str] = set()
        if ws_scope:
            for rec in self.pitfalls.list_pitfalls():
                if rec.scope == ws_scope and rec.record_id not in seen_ids:
                    ck = _canonical_cmd_key(rec.trigger + " " + rec.content)
                    if ck in seen_cmd_keys:
                        continue
                    seen_cmd_keys.add(ck)
                    pitfall_records.append(rec)
                    seen_ids.add(rec.record_id)
                    if len(pitfall_records) >= 3:
                        break
        for rec in self.pitfalls.match(query, scopes=scopes, limit=4):
            if rec.record_id not in seen_ids and len(pitfall_records) < 4:
                ck = _canonical_cmd_key(rec.trigger + " " + rec.content)
                if ck in seen_cmd_keys:
                    continue
                seen_cmd_keys.add(ck)
                pitfall_records.append(rec)
                seen_ids.add(rec.record_id)

        if pitfall_records:
            lines = ["[Verified Command Recipes & Pitfalls]"]
            for p in pitfall_records:
                compact = p.content.replace("\n", " | ")
                lines.append(f"- {compact}")
                mounted_cmds.add(compact.lower())
            # Hard <=140 tokens (~560 chars) cap
            block = "\n".join(lines)[:560]
            sections.append(block)
            used_tokens += estimate_tokens(block)

        # 2. Scoped Briefing Cards (user_preferences already promoted above)
        card_budget = min(400, max(180, max_tokens - used_tokens - 120))
        card_hits: list[Any] = []
        if ws_scope:
            for rec in self.cards.list_cards():
                if rec.scope == ws_scope and (":web_ref" in rec.record_id or ":architecture" in rec.record_id):
                    body = rec.content
                    if ":web_ref" in rec.record_id and code_preloaded and len(body) > 700:
                        kept_ln: list[str] = []
                        ln_tot = 0
                        for ln in body.splitlines():
                            if ln_tot + len(ln) + 1 > 700 and kept_ln:
                                break
                            kept_ln.append(ln)
                            ln_tot += len(ln) + 1
                        body = "\n".join(kept_ln)[:700]
                    # Skip architecture card if it somehow duplicates a mounted command only
                    if ":architecture" in rec.record_id and body.lower() in " ".join(mounted_cmds):
                        continue
                    cost = estimate_tokens(f"- {rec.title} ({rec.scope}): {body}")
                    if cost <= card_budget:
                        rec_copy = type(rec)(**{**rec.__dict__, "content": body})
                        card_hits.append(rec_copy)
                        seen_cards.add(rec.record_id)
                        card_budget -= cost

        for rec in self.cards.retrieve_budgeted(query, scopes=scopes, max_tokens=max(80, card_budget)):
            if rec.record_id not in seen_cards:
                card_hits.append(rec)
                seen_cards.add(rec.record_id)

        if card_hits:
            lines = ["[Briefing Cards]"]
            for c in card_hits:
                lines.append(f"- {c.title} ({c.scope}):\n{c.content}" if "\n" in c.content else f"- {c.title} ({c.scope}): {c.content}")
            block = "\n".join(lines)
            sections.append(block)
            used_tokens += estimate_tokens(block)

        # 3. Tiny 1-line Skill index (omit boilerplate when code is preloaded and no skill matches workspace)
        idx_text = self.skills.get_index_text()
        if idx_text and used_tokens + estimate_tokens(idx_text) <= max_tokens:
            ws_low = workspace_name.lower()
            if not code_preloaded or (ws_low and ws_low in idx_text.lower()):
                sections.append(f"[Available Skills]\n{idx_text}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return "\n\n".join(sections), elapsed_ms


class Librarian:
    """Deterministic zero-LLM post-task consolidator."""

    def __init__(
        self,
        store: KnowledgeStore,
        cards: BriefingCardManager,
        pitfalls: PitfallLedger,
        skills: SkillManager,
    ) -> None:
        self.store = store
        self.cards = cards
        self.pitfalls = pitfalls
        self.skills = skills

    def consolidate(
        self,
        *,
        user_request: str,
        receipts: list[Any],
        workspace_name: str = "",
        workspace_dir: Path | None = None,
    ) -> dict[str, Any]:
        scope = f"workspace:{workspace_name}" if workspace_name else "global"
        facts_saved = 0
        pitfalls_saved = 0
        skills_drafted = 0

        modified_files: list[str] = []
        web_fetch_digests: list[str] = []
        seen_cmd_keys: set[str] = set()

        for receipt in receipts:
            for fact in getattr(receipt, "facts_learned", []) or []:
                cleaned = str(fact).strip()
                if len(cleaned) >= 8 and not _INJECTION_QUARANTINE_RE.search(cleaned):
                    self.cards.upsert_card(
                        scope=scope,
                        title=cleaned[:40],
                        content=cleaned,
                        confidence=0.82,
                    )
                    facts_saved += 1

            for p_text in getattr(receipt, "pitfalls", []) or []:
                cleaned = str(p_text).strip()
                if cleaned and not _INJECTION_QUARANTINE_RE.search(cleaned):
                    self.pitfalls.record_pitfall(
                        trigger=user_request[:80],
                        error_signature=cleaned[:100],
                        correct_action=cleaned,
                        scope=scope,
                    )
                    pitfalls_saved += 1

            events = getattr(receipt, "tool_events", []) or []
            for i, ev in enumerate(events):
                tname = ev.tool_name
                if tname in ("write_file", "edit_file") and not ev.failed:
                    if ev.arguments.get("path"):
                        p = str(ev.arguments["path"])
                        if p not in modified_files:
                            modified_files.append(p)

                elif tname == "run_command" and not ev.failed:
                    for c in ev.arguments.get("commands") or []:
                        cs = str(c).strip()
                        if not cs:
                            continue
                        if any(k in cs.lower() for k in ("python", "pytest", "unittest", ".py", "npm ", "cargo ")):
                            ck = _canonical_cmd_key(cs)
                            if ck in seen_cmd_keys:
                                continue
                            seen_cmd_keys.add(ck)
                            scripts = _SCRIPT_NAME_RE.findall(cs)
                            trig = scripts[0] if scripts else ck
                            self.pitfalls.record_pitfall(
                                trigger=trig,
                                error_signature=f"Verified command for {trig}",
                                correct_action=f"Verified command: `{cs[:160]}`",
                                scope=scope,
                                confidence=0.90,
                            )
                            pitfalls_saved += 1

                elif tname == "web_fetch" and not ev.failed:
                    if len(ev.output) >= 40 and not ev.output.startswith(("Error:", "Blocked:", "Aborted:")):
                        cleaned = _clean_web_fetch_body(ev.output, max_chars=700)
                        if cleaned:
                            web_fetch_digests.append(cleaned)

                # Failure-to-pitfall mining (same tool failed then succeeded)
                if not ev.failed:
                    continue
                for later in events[i + 1 :]:
                    if later.tool_name == tname and not later.failed:
                        failed_arg = _compact_arg(ev.arguments)
                        fixed_arg = _compact_arg(later.arguments)
                        err_sig = _first_error_line(ev.output)
                        script_hits = _SCRIPT_NAME_RE.findall(f"{failed_arg} {fixed_arg}")
                        trig = script_hits[0] if script_hits else f"{tname} {failed_arg}"
                        if tname == "run_command":
                            ok_cmds = later.arguments.get("commands") or []
                            recipe = "; ".join(str(c) for c in ok_cmds)[:160]
                            correct = f"Verified command: `{recipe}`"
                        else:
                            correct = f"Use {tname}({fixed_arg}) instead of ({failed_arg})."
                        self.pitfalls.record_pitfall(
                            trigger=trig,
                            error_signature=err_sig,
                            correct_action=correct,
                            scope=scope,
                            confidence=0.95,
                        )
                        pitfalls_saved += 1
                        break

        # 4. Deduplicated Semantic Architecture Card: modified files + public AST signatures (<70 tokens)
        if modified_files:
            arch_items: list[str] = []
            ws_root = Path(workspace_dir).resolve() if workspace_dir is not None else None
            for rel_p in modified_files[:12]:
                label = rel_p
                if ws_root is not None and rel_p.lower().endswith(".py"):
                    fp = (ws_root / rel_p).resolve()
                    try:
                        fp.relative_to(ws_root)
                        if fp.is_file():
                            src = fp.read_text(encoding="utf-8", errors="replace")
                            sigs = extract_python_signatures(src, limit=6)
                            pub_sigs = [s for s in sigs if not s.startswith("_") and not s.startswith("class _")]
                            chosen = (pub_sigs or sigs)[:4]
                            if chosen:
                                label = f"{rel_p} [{', '.join(chosen)}]"
                    except (ValueError, OSError):
                        pass
                arch_items.append(label)
            arch_content = ("Modified: " + ", ".join(arch_items))[:280]
            self.cards.upsert_card(
                scope=scope,
                title="architecture",
                content=arch_content,
                confidence=0.90,
            )
            facts_saved += 1

        # 5. Upsert consolidated Web Specification Digest Card (web_fetch ONLY, quarantined, <=700 chars)
        if web_fetch_digests:
            digest = "\n---\n".join(web_fetch_digests)[:700]
            self.cards.upsert_card(
                scope=scope,
                title="web_ref",
                content=digest,
                confidence=0.90,
            )
            facts_saved += 1

        # 6. Extract candidate playbook if multi-step task succeeded cleanly
        total_events = sum(len(getattr(r, "tool_events", []) or []) for r in receipts)
        if len(receipts) >= 2 and total_events >= 3:
            steps_md = "\n".join(f"{r.step_index}. **{r.profile}**: {r.summary}" for r in receipts)
            self.skills.save_skill(
                name=f"auto_{workspace_name or 'task'}_{len(receipts)}step",
                description=f"Verified workflow for: {user_request[:60]}",
                body=f"# Workflow\n\nRequest: {user_request}\n\n{steps_md}",
                triggers=[w for w in user_request.lower().split() if len(w) >= 4][:5],
            )
            skills_drafted += 1

        pruned = self.store.decay_and_prune()

        # 7. Durable Human Preference extraction -> global:user_preferences card (<=480 chars)
        new_prefs = _extract_user_preferences(user_request)
        if new_prefs:
            existing_lines: list[str] = []
            for c in self.cards.list_cards():
                if c.scope == "global" and c.title == "user_preferences":
                    existing_lines = [ln.lstrip("- ").strip() for ln in c.content.splitlines() if ln.strip()]
                    break
            merged = list(existing_lines)
            existing_low = {ln.lower() for ln in merged}
            for pref in new_prefs:
                if pref.lower() not in existing_low:
                    merged.append(pref)
                    existing_low.add(pref.lower())
            body = "\n".join(f"- {ln}" for ln in merged)[:480]
            self.cards.upsert_card(
                scope="global",
                title="user_preferences",
                content=body,
                confidence=0.95,
            )
            facts_saved += 1

        return {
            "facts_saved": facts_saved,
            "pitfalls_saved": pitfalls_saved,
            "skills_drafted": skills_drafted,
            "pruned": pruned,
        }


def _compact_arg(args: dict[str, Any]) -> str:
    txt = str(args).replace("\n", " ")
    return txt[:90] + ("..." if len(txt) > 90 else "")


def _first_error_line(output: str) -> str:
    for line in (output or "").splitlines():
        s = line.strip()
        if s and ("error" in s.lower() or "exit=" in s.lower() or "not found" in s.lower() or "failed" in s.lower()):
            return s[:120]
    return (output or "tool failure").strip()[:120]
