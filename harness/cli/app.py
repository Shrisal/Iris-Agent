"""Interactive CLI & REPL application decoupled from presentation."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from harness import __version__
from harness.cli.commands import COMMAND_LOOKUP, filter_commands, format_help
from harness.config.env_loader import load_api_key, load_provider_credentials, register_all_env_secrets
from harness.config.manager import ConfigManager
from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.redactor import DEFAULT_REDACTOR
from harness.context.session import SessionThread
from harness.context.xray import build_workspace_xray
from harness.core.engine import HarnessEngine
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever, Librarian
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.mcp.config import MCPConfigStore, MCPServerConfig, import_external_mcp_configs
from harness.mcp.index import MCPToolIndex
from harness.mcp.manager import MCPManager
from harness.router.firewall import BillingFirewallError
from harness.router.models import Role
from harness.router.providers import PROVIDERS, get_provider, parse_provider_model
from harness.router.router import AdaptiveModelRouter, RouterExhaustedError
from harness.telemetry.spend_ledger import SpendLedger
from harness.telemetry.tracker import TelemetryTracker

_PERSONALITIES: dict[str, str] = {
    "concise": "Respond concisely with minimal fluff and direct answers.",
    "architect": "Think in systems, trade-offs, invariants, and clean module boundaries.",
    "mentor": "Explain the reasoning clearly while keeping code edits minimal and practical.",
    "hacker": "Move fast, verify with concrete commands, and favor pragmatic minimal fixes.",
}


def _repo_skills_dir() -> Path | None:
    cand = Path(__file__).resolve().parent.parent.parent / "skills"
    return cand if cand.is_dir() else None


class HarnessApp:
    """Wires config, router, knowledge layers, sessions, and engine for CLI/TUI/Gateway."""

    def __init__(
        self,
        workspace_dir: Path | None = None,
        *,
        iris_home: Path | None = None,
        session_id: str | None = None,
        model_override: str | None = None,
    ) -> None:
        self.config_manager = ConfigManager(iris_home=iris_home)
        self.config = HarnessConfig(workspace_dir=workspace_dir or Path.cwd())
        self.config_manager.apply_to_harness_config(self.config)
        if model_override and model_override.lower() != "auto":
            self.config.preferred_model_id = model_override

        self.api_key, self.key_source = load_api_key(self.config.workspace_dir, redactor=DEFAULT_REDACTOR)
        register_all_env_secrets(self.config.workspace_dir, redactor=DEFAULT_REDACTOR)
        self.spend_ledger = SpendLedger(self.config.db_path)
        self.router = AdaptiveModelRouter(
            self.config,
            api_key=self.api_key,
            redactor=DEFAULT_REDACTOR,
            spend_ledger=self.spend_ledger,
        )
        self.store = KnowledgeStore(self.config.db_path, redactor=DEFAULT_REDACTOR)
        self.cards = BriefingCardManager(self.store, self.config.cards_dir)
        self.pitfalls = PitfallLedger(self.store)
        self.skills = SkillManager(self.config.skills_dir, self.config.compiled_tools_dir, store=self.store)
        self.retriever = KnowledgeRetriever(self.cards, self.pitfalls, self.skills)
        self.librarian = Librarian(self.store, self.cards, self.pitfalls, self.skills)
        self.telemetry = TelemetryTracker()
        self.obs_cache = ObservationCache(persist_dir=self.config.obs_cache_dir)
        self.session = SessionThread(max_pairs=int(self.config_manager.get("session.max_history_pairs", 6)))
        self.mcp_config_store = MCPConfigStore(self.config_manager.home)
        self.mcp_index = MCPToolIndex(self.config.db_path)
        self.mcp_manager = MCPManager(self.mcp_config_store, self.mcp_index, redactor=DEFAULT_REDACTOR)
        self.engine = HarnessEngine(
            self.config,
            self.router,
            obs_cache=self.obs_cache,
            telemetry=self.telemetry,
            knowledge_retriever=self.retriever,
            librarian=self.librarian,
            redactor=DEFAULT_REDACTOR,
            session=self.session,
            mcp_manager=self.mcp_manager,
        )

        # Interactive session metadata
        self.session_id: str = session_id or self._new_session_id()
        self.session_title: str = ""
        self.goal: str = ""
        self.paused: bool = False
        self.prompt_queue: list[str] = []
        self.last_user_prompt: str = ""
        self.last_assistant_reply: str = ""
        self.last_receipts: list[Any] = []
        self.disabled_tools: set[str] = set(str(t) for t in (self.config_manager.get("tools.disabled", []) or []))
        self.engine.registry.disabled_tools = self.disabled_tools
        self.attachments: list[Any] = []
        self.started_at: dt.datetime = dt.datetime.now(dt.timezone.utc)
        self.should_exit: bool = False

    def _apply_session_directives(self, raw_prompt: str) -> str:
        """Attach active `/goal` and `/personality` directives cleanly without mutating user intent."""
        notes: list[str] = []
        if self.goal:
            notes.append(f"Session goal: {self.goal}")
        personality = str(self.config_manager.get("display.personality") or "").strip().lower()
        if personality and personality in _PERSONALITIES:
            notes.append(f"Style ({personality}): {_PERSONALITIES[personality]}")
        elif personality and personality not in ("none", "default", "off"):
            notes.append(f"Style: {personality}")
        if not notes:
            return raw_prompt
        return "[Session Directives]\n" + "\n".join(f"- {n}" for n in notes) + f"\n\n{raw_prompt}"

    async def run_user_turn(
        self,
        raw_prompt: str,
        *,
        on_token: Any | None = None,
        on_tool_event: Any | None = None,
        run_librarian: bool = True,
        await_librarian: bool = True,
    ) -> Any:
        """Run a user prompt through the engine with directives, librarian sync, and receipt tracking."""
        self.last_user_prompt = raw_prompt
        effective_prompt = self._apply_session_directives(raw_prompt)
        res = await self.engine.run_task(
            effective_prompt,
            run_librarian=run_librarian,
            await_librarian=await_librarian,
            on_token=on_token,
            on_tool_event=on_tool_event,
        )
        self.last_assistant_reply = res.answer
        self.last_receipts = list(res.receipts)
        return res

    def _new_session_id(self) -> str:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
        return f"{stamp}-{uuid.uuid4().hex[:6]}"

    def _extra_skill_dirs(self) -> list[Path]:
        dirs: list[Path] = [self.config.skills_dir, self.config_manager.skills_dir]
        repo_sd = _repo_skills_dir()
        if repo_sd is not None:
            dirs.append(repo_sd)
        return dirs

    def list_all_skills(self) -> list[dict[str, str]]:
        """Discover SKILL.md playbooks across workspace, ~/.iris/skills, and repo skills."""
        seen: dict[str, dict[str, str]] = {}
        for base in self._extra_skill_dirs():
            if not base.is_dir():
                continue
            for child in sorted(base.iterdir()):
                md = child / "SKILL.md"
                if not child.is_dir() or not md.is_file():
                    continue
                if child.name in seen:
                    continue
                raw = md.read_text(encoding="utf-8", errors="replace")
                desc = ""
                for ln in raw.splitlines():
                    s = ln.strip()
                    if s.lower().startswith("description:"):
                        desc = s.split(":", 1)[1].strip().strip('"').strip("'")
                        break
                    if s and not s.startswith(("#", "---", "name:")):
                        desc = s[:120]
                        break
                seen[child.name] = {
                    "name": child.name,
                    "description": desc or "SKILL.md playbook",
                    "path": str(md),
                }
        return list(seen.values())

    def save_session(self, out_path: Path | None = None) -> Path:
        """Persist current session metadata and conversation pairs to disk."""
        self.config_manager.ensure_dirs()
        target = out_path or (self.config_manager.sessions_dir / f"{self.session_id}.json")
        turns = [
            {
                "user": tr.user,
                "assistant": tr.assistant,
                "files_touched": list(tr.files_touched),
                "last_cmd_status": tr.last_cmd_status,
            }
            for tr in self.session._turns  # noqa: SLF001
        ]
        if target.suffix.lower() == ".md":
            lines = [f"# Iris Agent Session: {self.session_title or self.session_id}", ""]
            for i, tr in enumerate(turns, 1):
                lines.extend([f"## Turn {i}", f"**User:** {tr['user']}", "", f"**Iris:** {tr['assistant']}", ""])
            target.write_text("\n".join(lines), encoding="utf-8")
            return target
        payload = {
            "session_id": self.session_id,
            "title": self.session_title,
            "goal": self.goal,
            "workspace": str(self.config.workspace_dir),
            "model": self.config.preferred_model_id or "auto",
            "saved_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "turns": turns,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def load_session(self, session_id: str) -> bool:
        path = self.config_manager.sessions_dir / f"{session_id}.json"
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        self.session.clear()
        self.session_id = str(data.get("session_id") or session_id)
        self.session_title = str(data.get("title") or "")
        self.goal = str(data.get("goal") or "")
        for tr in data.get("turns", []):
            self.session.record_turn(str(tr.get("user", "")), str(tr.get("assistant", "")))
        return True

    def list_saved_sessions(self) -> list[dict[str, Any]]:
        sdir = self.config_manager.sessions_dir
        if not sdir.is_dir():
            return []
        rows: list[dict[str, Any]] = []
        for f in sorted(sdir.glob("*.json"), reverse=True):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "session_id": data.get("session_id", f.stem),
                        "title": data.get("title", ""),
                        "turns": len(data.get("turns", [])),
                        "saved_at": data.get("saved_at", ""),
                    }
                )
            except (OSError, ValueError):
                continue
        return rows

    def create_backup(self, label: str = "") -> Path:
        self.config_manager.ensure_dirs()
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
        safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label.strip())
        name = f"{stamp}_{safe_label}" if safe_label else stamp
        dst = self.config_manager.backups_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        if self.config_manager.config_path.is_file():
            shutil.copy2(self.config_manager.config_path, dst / "config.yaml")
        if self.config_manager.sessions_dir.is_dir():
            shutil.copytree(self.config_manager.sessions_dir, dst / "sessions", dirs_exist_ok=True)
        if self.config_manager.skills_dir.is_dir():
            shutil.copytree(self.config_manager.skills_dir, dst / "skills", dirs_exist_ok=True)
        return dst

    def run_bang_shell(self, cmd: str) -> str:
        """Execute a `!command` locally in the workspace directory."""
        clean = cmd.strip()
        if not clean:
            return "Usage: !<shell command>"
        if os.name == "nt":
            args = ["powershell", "-NoProfile", "-Command", clean]
        else:
            sh = shutil.which("bash") or "sh"
            args = [sh, "-c", clean]
        proc = subprocess.run(
            args,
            cwd=self.config.workspace_dir,
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()
        redacted = DEFAULT_REDACTOR.redact_text(out[:4000])
        return f"$ {clean} [exit={proc.returncode}]\n{redacted}".strip()

    async def handle_command(self, line: str) -> str:
        raw_line = line.strip()
        if raw_line.startswith("!"):
            return self.run_bang_shell(raw_line[1:])

        parts = raw_line.split(maxsplit=1)
        raw_cmd = parts[0].lstrip("/").lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        cdef = COMMAND_LOOKUP.get(raw_cmd)
        cmd = cdef.name if cdef is not None else raw_cmd

        # --- Session ---
        if cmd in ("new", "clear"):
            self.session.clear()
            self.session_id = self._new_session_id()
            self.session_title = arg if cmd == "new" and arg else ""
            self.goal = ""
            if cmd == "clear":
                return "Cleared active conversation thread and started a new session."
            return f"Started new session: {self.session_id}" + (f" ({self.session_title})" if self.session_title else "")

        if cmd == "history":
            rendered = self.session.render()
            return rendered or "No conversation history in this session yet."

        if cmd == "save":
            out_path = Path(arg).expanduser() if arg else None
            if out_path is not None and not out_path.is_absolute():
                out_path = self.config.workspace_dir / out_path
            saved = self.save_session(out_path)
            return f"Saved session to {saved}"

        if cmd == "retry":
            if not self.last_user_prompt:
                return "No previous message to retry."
            res = await self.run_user_turn(self.last_user_prompt)
            return res.answer

        if cmd == "undo":
            steps = 1
            if arg.isdigit():
                steps = max(1, int(arg))
            restored_all: list[str] = []
            for _ in range(steps):
                restored = self.engine.undo_last_turn()
                if not restored:
                    break
                restored_all.extend(restored)
            if not restored_all:
                return "Nothing to undo."
            return "Restored previous turn(s):\n" + "\n".join(f"  - {p}" for p in restored_all)

        if cmd == "rollback":
            return "Use `/undo [N]` to restore recent file checkpoints (checkpoint stack active)."

        if cmd == "title":
            if not arg:
                return f"Session title: {self.session_title or '(untitled)'} (id={self.session_id})"
            self.session_title = arg
            return f"Session title set to: {arg}"

        if cmd == "sessions":
            sub_parts = arg.split(maxsplit=1)
            sub = sub_parts[0].lower() if sub_parts else "list"
            sub_arg = sub_parts[1].strip() if len(sub_parts) > 1 else ""
            if sub == "list":
                rows = self.list_saved_sessions()
                if not rows:
                    return "No saved sessions found."
                return "\n".join(
                    f"- {r['session_id']}"
                    + (f" ({r['title']})" if r["title"] else "")
                    + f" — {r['turns']} turn(s)"
                    for r in rows[:20]
                )
            if sub == "load" and sub_arg:
                return (
                    f"Loaded session {sub_arg}."
                    if self.load_session(sub_arg)
                    else f"Session '{sub_arg}' not found."
                )
            if sub == "delete" and sub_arg:
                p = self.config_manager.sessions_dir / f"{sub_arg}.json"
                if p.is_file():
                    p.unlink()
                    return f"Deleted session {sub_arg}."
                return f"Session '{sub_arg}' not found."
            return "Usage: /sessions [list|load <id>|delete <id>]"

        if cmd == "branch":
            old_id = self.session_id
            self.save_session()
            self.session_id = self._new_session_id()
            if arg:
                self.session_title = arg
            return f"Branched from {old_id} -> {self.session_id}"

        if cmd == "worktree":
            return self._handle_worktree(arg)

        if cmd == "compress":
            if "--preview" in arg or "--dry-run" in arg:
                return f"Session has {len(self.session)} turn(s); folding saved {self.engine.folder.total_tokens_saved_est} tokens."
            keep_n = 2
            tokens = arg.split()
            if len(tokens) >= 2 and tokens[0] == "here" and tokens[1].isdigit():
                keep_n = max(1, int(tokens[1]))
            before = len(self.session._turns)  # noqa: SLF001
            if before > keep_n:
                self.session._turns = self.session._turns[-keep_n:]  # noqa: SLF001
            after = len(self.session._turns)  # noqa: SLF001
            return f"Compressed session history: {before} -> {after} turn(s)."

        if cmd == "backup":
            sub_parts = arg.split(maxsplit=1)
            sub = sub_parts[0].lower() if sub_parts else "create"
            sub_arg = sub_parts[1].strip() if len(sub_parts) > 1 else ""
            if sub == "create":
                dst = self.create_backup(sub_arg)
                return f"Created backup snapshot: {dst}"
            if sub == "list":
                bdir = self.config_manager.backups_dir
                if not bdir.is_dir():
                    return "No backups yet."
                items = sorted(p.name for p in bdir.iterdir() if p.is_dir())
                return "\n".join(f"- {name}" for name in items) if items else "No backups yet."
            if sub == "restore" and sub_arg:
                src = self.config_manager.backups_dir / sub_arg
                if not src.is_dir():
                    return f"Backup '{sub_arg}' not found."
                if (src / "config.yaml").is_file():
                    shutil.copy2(src / "config.yaml", self.config_manager.config_path)
                    self.config_manager.load()
                    self.config_manager.apply_to_harness_config(self.config)
                return f"Restored backup '{sub_arg}'."
            return "Usage: /backup [create [label]|list|restore <id>]"

        if cmd == "plan":
            if not arg:
                return "Usage: /plan <task description>"
            steps = await self.engine.planner.create_plan(
                arg,
                knowledge_briefing=build_workspace_xray(self.config.workspace_dir),
            )
            self.config_manager.ensure_dirs()
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
            plan_path = self.config_manager.plans_dir / f"plan-{stamp}.md"
            lines = [f"# Plan: {arg}", ""]
            for s in steps:
                lines.append(f"{s.index}. **[{s.profile.value}]** {s.objective}")
                if s.acceptance_criteria:
                    lines.append(f"   - Verify: {s.acceptance_criteria}")
            content = "\n".join(lines)
            plan_path.write_text(content + "\n", encoding="utf-8")
            return f"{content}\n\nSaved plan to {plan_path}"

        if cmd == "goal":
            if not arg or arg.lower() == "show":
                return f"Active goal: {self.goal or '(none)'}"
            if arg.lower() == "clear":
                self.goal = ""
                return "Cleared active goal."
            self.goal = arg
            return f"Set session goal: {arg}"

        if cmd == "refine":
            if not self.last_user_prompt:
                return "No completed turns to refine yet."
            report = self.librarian.consolidate(
                user_request=self.last_user_prompt,
                receipts=self.last_receipts,
                workspace_name=self.config.workspace_dir.name,
                workspace_dir=self.config.workspace_dir,
            )
            return f"Refined knowledge store: {json.dumps(report)}"

        if cmd == "review":
            diff = self._git_diff()
            focus = f" Focus: {arg}" if arg else ""
            if not diff:
                return f"No uncommitted git changes to review.{focus}"
            return f"Reviewing current git diff ({len(diff.splitlines())} lines).{focus}\n{diff[:2000]}"

        if cmd == "queue":
            if not arg or arg.lower() == "list":
                if not self.prompt_queue:
                    return "Prompt queue is empty."
                return "\n".join(f"{i}. {p}" for i, p in enumerate(self.prompt_queue, 1))
            if arg.lower() == "clear":
                self.prompt_queue.clear()
                return "Cleared prompt queue."
            if arg.lower().startswith("rm "):
                idx_s = arg[3:].strip()
                if idx_s.isdigit():
                    idx = int(idx_s) - 1
                    if 0 <= idx < len(self.prompt_queue):
                        removed = self.prompt_queue.pop(idx)
                        return f"Removed queued prompt: {removed}"
                return "Usage: /queue rm <N>"
            self.prompt_queue.append(arg)
            return f"Queued prompt #{len(self.prompt_queue)}: {arg}"

        if cmd == "stop":
            cleared = len(self.prompt_queue)
            self.prompt_queue.clear()
            return f"Stopped pending work (cleared {cleared} queued prompt(s))."

        if cmd == "pause":
            if arg.lower() == "off":
                self.paused = False
                return "Resumed task execution."
            self.paused = True
            return "Paused new task execution. Use '/pause off' to resume."

        # --- Configuration ---
        if cmd == "config":
            return self._handle_config(arg)

        if cmd == "providers":
            return self._handle_providers(arg)

        if cmd == "model":
            persist = "--global" in arg
            clean_arg = arg.replace("--global", "").strip()
            if not clean_arg:
                active_prov = self.config.active_provider or "openrouter"
                active = self.config.preferred_model_id or "auto"
                lines = [f"Active provider: {active_prov} | Active model: {active}"]
                if active_prov == "openrouter" and self.api_key:
                    report = await self.router.refresh_catalog()
                    lines.append("Top qualifying models:")
                    for m in report.qualifying_models[:10]:
                        lines.append(
                            f"  - {m.model_id} (in=${m.prompt_cost * 1_000_000:.3f}/1M, out=${m.completion_cost * 1_000_000:.3f}/1M)"
                        )
                return "\n".join(lines)
            if clean_arg.lower() == "auto":
                self.config.active_provider = "openrouter"
                self.config.preferred_model_id = None
                if persist:
                    self.config_manager.set("model.provider", "openrouter", save=False)
                    self.config_manager.set("model.default", "auto")
                return "Model selection reset to auto (openrouter)."

            pdef, resolved_model = parse_provider_model(clean_arg, default_provider=self.config.active_provider)
            if pdef.id != "openrouter":
                self.config.active_provider = pdef.id
                self.config.preferred_model_id = resolved_model
                if persist:
                    self.config_manager.set("model.provider", pdef.id, save=False)
                    self.config_manager.set("model.default", resolved_model)
                key, _ = load_provider_credentials(pdef.id, self.config.workspace_dir, redactor=DEFAULT_REDACTOR)
                key_note = (
                    "key=ready"
                    if key or pdef.auth_type != "api_key"
                    else f"key=MISSING (set {'/'.join(pdef.api_key_env_vars)})"
                )
                return f"Switched active provider/model to {pdef.id}:{resolved_model} ({key_note})."

            if not self.api_key:
                self.config.active_provider = "openrouter"
                self.config.preferred_model_id = resolved_model
                if persist:
                    self.config_manager.set("model.provider", "openrouter", save=False)
                    self.config_manager.set("model.default", resolved_model)
                return f"Set preferred model to openrouter:{resolved_model} (offline; will validate on next API call)."
            report = await self.router.refresh_catalog()
            match = next((m for m in report.qualifying_models if m.model_id == resolved_model), None)
            if match is None:
                return f"Blocked/not found: '{resolved_model}' is not in the qualifying pool under the current price ceiling."
            self.router.firewall.check_registry_gate(match)
            self.config.active_provider = "openrouter"
            self.config.preferred_model_id = match.model_id
            if persist:
                self.config_manager.set("model.provider", "openrouter", save=False)
                self.config_manager.set("model.default", match.model_id)
            return f"Switched active model to openrouter:{match.model_id} (Lock 1 PASS)."

        if cmd == "models":
            if not self.api_key:
                return "No API_KEY found in .env / ~/.iris/.env."
            report = await self.router.refresh_catalog(force=True)
            lines = [
                f"Endpoint: {report.used_endpoint}",
                f"Catalog models: {report.total_user_models} | Rejected over ceiling: {report.rejected_over_ceiling}",
                f"Qualifying models: {len(report.qualifying_models)}",
            ]
            for m in report.qualifying_models[:15]:
                flags = []
                if m.supports_native_tools:
                    flags.append("tools")
                if m.supports_reasoning:
                    flags.append("reasoning")
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                lines.append(
                    f"  - {m.model_id} (ctx={m.context_length}, "
                    f"in=${m.prompt_cost * 1_000_000:.3f}/1M, out=${m.completion_cost * 1_000_000:.3f}/1M){flag_str}"
                )
            return "\n".join(lines)

        if cmd == "personality":
            if not arg:
                cur = self.config_manager.get("display.personality") or "default"
                return f"Personality: {cur} (available: {', '.join(_PERSONALITIES)}, off)"
            if arg.lower() in ("off", "none", "default"):
                self.config_manager.set("display.personality", None)
                return "Personality reset to default."
            self.config_manager.set("display.personality", arg.lower())
            return f"Personality set to '{arg.lower()}'."

        if cmd == "reasoning":
            if not arg:
                return f"Reasoning level: {self.config_manager.get('model.reasoning', 'auto')}"
            if arg.lower() not in ("auto", "off", "low", "medium", "high"):
                return "Usage: /reasoning [auto|off|low|medium|high]"
            self.config_manager.set("model.reasoning", arg.lower())
            return f"Reasoning level set to: {arg.lower()}"

        if cmd == "skin":
            valid = ("iris", "midnight", "matrix", "amber", "mono")
            if not arg or arg.lower() == "list":
                return f"Active skin: {self.config_manager.get('display.skin', 'iris')} (available: {', '.join(valid)})"
            if arg.lower() not in valid:
                return f"Unknown skin '{arg}'. Available: {', '.join(valid)}"
            self.config_manager.set("display.skin", arg.lower())
            return f"Display skin set to: {arg.lower()}"

        if cmd == "statusbar":
            cur = bool(self.config_manager.get("display.statusbar", True))
            self.config_manager.set("display.statusbar", not cur)
            return f"Status bar: {'ON' if not cur else 'OFF'}"

        if cmd == "timestamps":
            cur = bool(self.config_manager.get("display.timestamps", False))
            self.config_manager.set("display.timestamps", not cur)
            return f"Timestamps: {'ON' if not cur else 'OFF'}"

        if cmd == "verbose":
            order = ("quiet", "normal", "verbose")
            cur = str(self.config_manager.get("display.verbose", "normal"))
            nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "normal"
            self.config_manager.set("display.verbose", nxt)
            return f"Verbosity: {nxt}"

        if cmd == "yolo":
            cur = str(self.config_manager.get("tools.approval_mode", "normal"))
            nxt = "normal" if cur == "yolo" else "yolo"
            self.config_manager.set("tools.approval_mode", nxt)
            return f"Approval mode: {nxt}"

        if cmd == "approvals":
            if not arg:
                return f"Approval mode: {self.config_manager.get('tools.approval_mode', 'normal')}"
            if arg.lower() not in ("strict", "normal", "yolo"):
                return "Usage: /approvals [strict|normal|yolo]"
            self.config_manager.set("tools.approval_mode", arg.lower())
            return f"Approval mode set to: {arg.lower()}"

        # --- Tools, Skills & Knowledge ---
        if cmd == "tools":
            return self._handle_tools(arg)

        if cmd == "toolsets":
            groups = sorted(self.engine.registry.mounted_groups())
            avail = sorted(self.engine.registry.available_groups()) if hasattr(self.engine.registry, "available_groups") else groups
            return f"Mounted groups: {', '.join(groups)}\nAvailable groups: {', '.join(avail)}"

        if cmd == "skills":
            return self._handle_skills(arg)

        if cmd == "memory":
            cards = self.cards.list_cards()
            if not cards:
                return "No Briefing Cards stored yet."
            return "\n".join(f"- [{c.scope}] {c.title} (conf={c.confidence:.2f})" for c in cards)

        if cmd == "mcp":
            return await self._handle_mcp(arg)

        if cmd == "schedule":
            return await self._handle_schedule(arg)

        if cmd == "attach":
            return self._handle_attach(arg)

        if cmd == "voice":
            return self._handle_voice(arg)

        if cmd == "pitfalls":
            items = self.pitfalls.list_pitfalls()
            if not items:
                return "No Pitfalls recorded yet."
            return "\n".join(f"- [{p.scope}] {p.title}" for p in items)

        if cmd == "learn":
            if not arg:
                return "Usage: /learn <preference or rule>"
            existing_lines: list[str] = []
            for c in self.cards.list_cards():
                if c.scope == "global" and c.title == "user_preferences":
                    existing_lines = [ln.lstrip("- ").strip() for ln in c.content.splitlines() if ln.strip()]
                    break
            if arg.lower() not in {ln.lower() for ln in existing_lines}:
                existing_lines.append(arg)
            body = "\n".join(f"- {ln}" for ln in existing_lines)[:480]
            self.cards.upsert_card(scope="global", title="user_preferences", content=body, confidence=0.95)
            return f"Saved preference: {arg}"

        if cmd == "forget":
            if not arg:
                return "Usage: /forget <keyword>"
            kw = arg.lower()
            removed = 0
            for c in self.cards.list_cards():
                if c.scope == "global" and c.title == "user_preferences":
                    kept = [ln for ln in c.content.splitlines() if kw not in ln.lower()]
                    if len(kept) != len(c.content.splitlines()):
                        removed += len(c.content.splitlines()) - len(kept)
                        new_body = "\n".join(kept).strip()
                        self.cards.upsert_card(scope="global", title="user_preferences", content=new_body, confidence=0.95)
            return f"Removed {removed} matching preference line(s) for '{arg}'."

        if cmd == "init":
            xray = build_workspace_xray(self.config.workspace_dir)
            agents_path = self.config.workspace_dir / "AGENTS.md"
            body = (
                f"# AGENTS.md — {self.config.workspace_dir.name}\n\n"
                "Generated by Iris Agent `/init`.\n\n"
                "## Workspace Overview\n\n"
                f"```text\n{xray}\n```\n"
            )
            agents_path.write_text(body, encoding="utf-8")
            return f"Generated {agents_path}"

        if cmd == "reload":
            target = arg.lower() or "all"
            reloaded: list[str] = []
            if target in ("all", "config"):
                self.config_manager.load()
                self.config_manager.apply_to_harness_config(self.config)
                reloaded.append("config.yaml")
            if target in ("all", "env"):
                self.api_key, self.key_source = load_api_key(self.config.workspace_dir, redactor=DEFAULT_REDACTOR)
                register_all_env_secrets(self.config.workspace_dir, redactor=DEFAULT_REDACTOR)
                self.router.api_key = self.api_key
                self.router.catalog.api_key = self.api_key
                reloaded.append(f".env ({self.key_source or 'missing'})")
            if target in ("all", "skills"):
                self.skills.discover()
                reloaded.append(f"skills ({len(self.list_all_skills())})")
            return "Reloaded: " + ", ".join(reloaded)

        # --- Info & Exit ---
        if cmd == "help":
            return format_help(arg)

        if cmd == "palette":
            matches = filter_commands(arg, limit=15)
            return "\n".join(f"  /{c.name} — {c.description}" for c in matches)

        if cmd == "status":
            uptime_s = int((dt.datetime.now(dt.timezone.utc) - self.started_at).total_seconds())
            return (
                f"Iris Agent v{__version__}\n"
                f"Session: {self.session_id}" + (f" ({self.session_title})" if self.session_title else "") + "\n"
                f"Model: {self.config.preferred_model_id or 'auto'} | Sandbox: {self.config.sandbox_mode}\n"
                f"Turns: {len(self.session)} | Tokens: {self.telemetry.total_tokens} | Cost: ${self.telemetry.total_cost_usd:.6f}\n"
                f"Uptime: {uptime_s}s | Config: {self.config_manager.path()}"
            )

        if cmd == "preflight":
            return await self.run_preflight()

        if cmd == "budget":
            return self.spend_ledger.format_budget_report(self.config)

        if cmd == "usage":
            return self.telemetry.format_report() + "\n---\n" + self.spend_ledger.format_budget_report(self.config)

        if cmd == "context":
            ids = self.obs_cache.list_ids()
            return (
                f"Mounted tool groups: {sorted(self.engine.registry.mounted_groups())}\n"
                f"Cached observations: {len(ids)} ({', '.join(ids[:10])})\n"
                f"Folded tokens saved: {self.engine.folder.total_tokens_saved_est}"
            )

        if cmd == "diff":
            d = self._git_diff()
            return d[:4000] if d else "Working tree clean (no git diff)."

        if cmd == "copy":
            if not self.last_assistant_reply:
                return "No assistant response to copy yet."
            if os.name == "nt":
                subprocess.run(["clip"], input=self.last_assistant_reply, text=True, check=False)
                return f"Copied {len(self.last_assistant_reply)} chars to clipboard."
            return "Clipboard copy is currently available on Windows; use /save to export."

        if cmd == "platforms":
            plats = self.config_manager.get("gateway.platforms", {}) or {}
            lines = [f"Gateway endpoint: http://{self.config_manager.get('gateway.host', '127.0.0.1')}:{self.config_manager.get('gateway.port', 8787)}"]
            for name, cfg in plats.items():
                enabled = bool(cfg.get("enabled")) if isinstance(cfg, dict) else False
                lines.append(f"  - {name}: {'enabled' if enabled else 'disabled'}")
            return "\n".join(lines)

        if cmd == "version":
            return f"Iris Agent v{__version__}"

        if cmd == "debug":
            issues = self.config_manager.check()
            return json.dumps(
                {
                    "version": __version__,
                    "iris_home": str(self.config_manager.home),
                    "config_exists": self.config_manager.config_path.is_file(),
                    "config_issues": issues,
                    "api_key_source": self.key_source or "MISSING",
                    "session_id": self.session_id,
                    "turns": len(self.session),
                    "tokens": self.telemetry.total_tokens,
                },
                indent=2,
            )

        if cmd == "quit":
            self.should_exit = True
            return "Bye."

        return f"Unknown command '/{raw_cmd}'. Type /help to see all commands."

    def _handle_config(self, arg: str) -> str:
        parts = arg.split(maxsplit=2)
        sub = parts[0].lower() if parts else "show"
        if sub == "show":
            return self.config_manager.show()
        if sub == "path":
            return str(self.config_manager.path())
        if sub == "check":
            issues = self.config_manager.check()
            return "Config OK (no issues found)." if not issues else "\n".join(f"- {i}" for i in issues)
        if sub == "get" and len(parts) >= 2:
            val = self.config_manager.get(parts[1])
            return f"{parts[1]} = {val!r}"
        if sub == "set" and len(parts) >= 3:
            new_val = self.config_manager.set(parts[1], parts[2])
            self.config_manager.apply_to_harness_config(self.config)
            return f"Updated {parts[1]} = {new_val!r}"
        return "Usage: /config [show|get <key>|set <key> <val>|path|check]"

    def _handle_providers(self, arg: str) -> str:
        persist = "--global" in arg
        clean = arg.replace("--global", "").strip()
        parts = clean.split(maxsplit=2)
        sub = parts[0].lower() if parts else "list"
        if sub == "set" and len(parts) >= 2:
            pdef = get_provider(parts[1])
            if pdef is None:
                return f"Unknown provider '{parts[1]}'. Run /providers to list all {len(PROVIDERS)} supported providers."
            model_id = parts[2].strip() if len(parts) >= 3 else (pdef.default_model or "auto")
            self.config.active_provider = pdef.id
            self.config.preferred_model_id = None if (pdef.id == "openrouter" and model_id == "auto") else model_id
            if persist:
                self.config_manager.set("model.provider", pdef.id, save=False)
                self.config_manager.set("model.default", model_id)
            key, _ = load_provider_credentials(pdef.id, self.config.workspace_dir, redactor=DEFAULT_REDACTOR)
            key_state = "ready" if key or pdef.auth_type != "api_key" else f"MISSING ({'/'.join(pdef.api_key_env_vars)})"
            return f"Active provider set to {pdef.id} ({pdef.name}) | model: {model_id} | key: {key_state}"
        if sub != "list":
            return "Usage: /providers [list|set <provider> [model]] [--global]"
        lines = [f"[Supported Providers ({len(PROVIDERS)}) — active: {self.config.active_provider}]"]
        for p in PROVIDERS:
            key, _ = load_provider_credentials(p.id, self.config.workspace_dir, redactor=DEFAULT_REDACTOR)
            if p.auth_type == "none":
                status = "ready (local)"
            elif p.auth_type == "optional_key":
                status = "ready (keyless ok)" if not key else "ready"
            else:
                status = "ready" if key else "unset"
            env_hint = p.api_key_env_vars[0] if p.api_key_env_vars else "(none)"
            marker = "*" if p.id == self.config.active_provider else " "
            lines.append(
                f"{marker} {p.id:<11} {status:<17} {p.transport:<18} {(p.default_model or 'auto')[:24]:<24} {env_hint}"
            )
        return "\n".join(lines)

    def _handle_tools(self, arg: str) -> str:
        parts = arg.split()
        sub = parts[0].lower() if parts else "list"
        if sub == "list":
            schemas = self.engine.registry.get_schemas()
            active_names = {str((sc.get("function") or sc).get("name", "")) for sc in schemas}
            all_names = sorted(active_names | set(self.disabled_tools))
            lines: list[str] = []
            for name in all_names:
                state = "disabled" if name in self.disabled_tools else "enabled"
                lines.append(f"  - {name} [{state}]")
            return "\n".join(lines) if lines else "No tools registered."
        if sub == "disable" and len(parts) >= 2:
            for t in parts[1:]:
                self.disabled_tools.add(t)
            self.engine.registry.disabled_tools = self.disabled_tools
            self.config_manager.set("tools.disabled", sorted(self.disabled_tools))
            return f"Disabled: {', '.join(parts[1:])}"
        if sub == "enable" and len(parts) >= 2:
            for t in parts[1:]:
                self.disabled_tools.discard(t)
            self.engine.registry.disabled_tools = self.disabled_tools
            self.config_manager.set("tools.disabled", sorted(self.disabled_tools))
            return f"Enabled: {', '.join(parts[1:])}"
        return "Usage: /tools [list|enable <name>|disable <name>]"

    def _handle_skills(self, arg: str) -> str:
        parts = arg.split(maxsplit=1)
        sub = parts[0].lower() if parts else "list"
        sub_arg = parts[1].strip() if len(parts) > 1 else ""
        if sub == "import-hermes":
            res = self.config_manager.import_from_hermes(Path(sub_arg) if sub_arg else None)
            if not res["found"]:
                return f"Hermes home not found at {res['source']}."
            return f"Imported {len(res['imported_skills'])} skill(s) and {len(res['imported_keys'])} config key(s)."
        all_skills = self.list_all_skills()
        if sub == "show" and sub_arg:
            match = next((s for s in all_skills if s["name"] == sub_arg), None)
            if match is None:
                return f"Skill '{sub_arg}' not found."
            return Path(match["path"]).read_text(encoding="utf-8", errors="replace")[:3000]
        if sub == "search" and sub_arg:
            q = sub_arg.lower()
            matches = [s for s in all_skills if q in s["name"].lower() or q in s["description"].lower()]
            if not matches:
                return f"No skills match '{sub_arg}'."
            return "\n".join(f"- {s['name']}: {s['description']}" for s in matches)
        if not all_skills:
            return "No SKILL.md playbooks found."
        return "\n".join(f"- {s['name']}: {s['description']}" for s in all_skills)

    async def _handle_mcp(self, arg: str) -> str:
        parts = arg.split()
        sub = parts[0].lower() if parts else "list"
        if sub == "list":
            servers = self.mcp_manager.list_servers()
            counts = self.mcp_index.server_counts()
            if not servers:
                return "No MCP servers configured. Use `iris mcp add` or `iris mcp import`."
            lines = [f"MCP config: {self.mcp_config_store.path}"]
            for s in servers:
                target = s.url if s.url else f"{s.command} {' '.join(s.args)}".strip()
                lines.append(
                    f"  - {s.name} [{s.transport}] ({counts.get(s.name, 0)} indexed tools, enabled={s.enabled}) -> {target}"
                )
            return "\n".join(lines)
        if sub == "import":
            src = parts[1] if len(parts) > 1 else None
            imported, sources = import_external_mcp_configs(src)
            if not imported:
                return "No MCP servers found in external configs."
            existing = self.mcp_config_store.load()
            existing.update(imported)
            self.mcp_config_store.save(existing)
            return f"Imported {len(imported)} MCP server(s) from {', '.join(sources)}."
        if sub == "test" and len(parts) > 1:
            res = await self.mcp_manager.test_server(parts[1])
            if res.get("ok"):
                return f"OK: '{parts[1]}' ({res['transport']}) indexed {res['tool_count']} tool(s)."
            return f"FAIL: '{parts[1]}': {res.get('error')}"
        if sub == "remove" and len(parts) > 1:
            ok = self.mcp_config_store.remove_server(parts[1])
            self.mcp_index.remove_server(parts[1])
            return f"Removed MCP server '{parts[1]}'." if ok else f"MCP server '{parts[1]}' not found."
        if sub == "add" and len(parts) >= 3:
            name, first = parts[1], parts[2]
            is_url = first.startswith(("http://", "https://"))
            cfg = MCPServerConfig(
                name=name,
                transport=("sse" if "/sse" in first.lower() else "http") if is_url else "stdio",
                command="" if is_url else first,
                args=[] if is_url else parts[3:],
                url=first if is_url else "",
            )
            self.mcp_config_store.add_server(cfg)
            return f"Added MCP server '{name}' ({cfg.transport})."
        return "Usage: /mcp [list|add <name> <cmd-or-url>|remove <name>|test <name>|import [path]]"

    async def _handle_schedule(self, arg: str) -> str:
        import shlex

        from harness.cron.runner import CronRunner
        from harness.cron.store import CronStore

        try:
            parts = shlex.split(arg) if arg else []
        except ValueError:
            parts = arg.split()
        sub = parts[0].lower() if parts else "list"
        store = CronStore(self.config_manager.home / "cron.db")
        runner = CronRunner(store, self.config_manager.home)
        try:
            if sub == "list":
                jobs = store.list_jobs()
                if not jobs:
                    return "No scheduled jobs configured. Use `/schedule add <name> \"<when>\" \"<prompt>\"`."
                return "\n".join(
                    f"- {j.name} [{j.schedule_expr}] cap=${j.max_run_usd:.4f} delivery={j.delivery} last={j.last_status or 'never'}"
                    for j in jobs
                )
            if sub == "add" and len(parts) >= 4:
                job = store.add_job(
                    name=parts[1],
                    schedule_expr=parts[2],
                    prompt=parts[3],
                    workspace_dir=self.config.workspace_dir,
                )
                return f"Scheduled '{job.name}' ({job.cron_expr or 'one-shot'}) cap=${job.max_run_usd:.4f}."
            if sub == "remove" and len(parts) >= 2:
                return f"Removed '{parts[1]}'." if store.remove_job(parts[1]) else f"Job '{parts[1]}' not found."
            if sub == "run" and len(parts) >= 2:
                job = store.get_job(parts[1])
                if job is None:
                    return f"Job '{parts[1]}' not found."
                rec = await runner.run_job(job)
                return f"[{rec.status}] {rec.summary[:300]} (cost=${rec.cost_usd:.6f})"
            if sub == "history":
                runs = store.list_runs(limit=10)
                if not runs:
                    return "No cron run history yet."
                return "\n".join(f"- [{r.status}] {r.run_id} cost=${r.cost_usd:.6f}" for r in runs)
            return 'Usage: /schedule [list|add <name> "<when>" "<prompt>"|remove <name>|run <name>|history]'
        finally:
            store.close()

    def _handle_attach(self, arg: str) -> str:
        from harness.tools.multimodal import load_attachment

        s = (arg or "").strip()
        if not s or s.lower() == "list":
            if not self.attachments:
                return "No attachments queued. Use `/attach <path>`."
            return "\n".join(f"- [{a.kind}] {a.path} ({a.size_bytes} bytes)" for a in self.attachments)
        if s.lower() == "clear":
            self.attachments.clear()
            return "Cleared all attachments."
        try:
            att = load_attachment(s)
            self.attachments.append(att)
            return f"Attached [{att.kind}] {Path(att.path).name} ({att.size_bytes} bytes)."
        except Exception as exc:  # noqa: BLE001
            return f"Error attaching file: {exc}"

    def _handle_voice(self, arg: str) -> str:
        from harness.tools.multimodal import VoiceEngine

        ve = VoiceEngine()
        parts = (arg or "").split(maxsplit=1)
        sub = parts[0].lower() if parts else "status"
        if sub == "speak" and len(parts) > 1:
            return ve.speak(parts[1])
        return json.dumps(ve.status(), indent=2)

    def _handle_worktree(self, arg: str) -> str:
        parts = arg.split(maxsplit=1)
        sub = parts[0].lower() if parts else "list"
        sub_arg = parts[1].strip() if len(parts) > 1 else ""
        if sub == "list":
            cmd = ["git", "worktree", "list"]
        elif sub == "prune":
            cmd = ["git", "worktree", "prune"]
        elif sub == "new" and sub_arg:
            wt_dir = self.config.workspace_dir.parent / f"{self.config.workspace_dir.name}-{sub_arg}"
            cmd = ["git", "worktree", "add", str(wt_dir), "-b", f"iris/{sub_arg}"]
        else:
            return "Usage: /worktree [list|new <name>|prune]"
        proc = subprocess.run(cmd, cwd=self.config.workspace_dir, capture_output=True, text=True, check=False)
        return (proc.stdout + proc.stderr).strip() or f"git worktree {sub} completed."

    def _git_diff(self) -> str:
        proc = subprocess.run(
            ["git", "diff", "--stat"],
            cwd=self.config.workspace_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        return (proc.stdout or "").strip()

    async def run_preflight(self) -> str:
        lines = [
            f"Iris Agent v{__version__} | Ceiling=${self.config.max_input_price_per_million:.2f}/${self.config.max_output_price_per_million:.2f} per 1M",
            f"API key source: {self.key_source or 'MISSING'} (redactor secrets: {DEFAULT_REDACTOR.registered_count})",
        ]
        from harness.router.models import ModelInfo

        paid_model = ModelInfo(
            model_id="openai/expensive-test",
            name="Over-ceiling test",
            prompt_cost=15.0 / 1_000_000,
            completion_cost=75.0 / 1_000_000,
            request_cost=0.0,
            image_cost=0.0,
        )
        try:
            self.router.firewall.check_registry_gate(paid_model)
            lines.append("Lock 1 FAILED (allowed over-ceiling model)!")
        except BillingFirewallError:
            lines.append("Lock 1 OK: Over-ceiling model ($15/$75 per 1M) hard-blocked.")

        if self.config.enable_ollama_fallback:
            ollama_models = await self.router.ollama.list_local_models()
            lines.append(f"Ollama fallback models available: {len(ollama_models)}")
        else:
            lines.append("Ollama fallback: DISABLED (OpenRouter only)")

        if self.api_key:
            report = await self.router.refresh_catalog(force=True)
            lines.append(
                f"Live OpenRouter qualifying chat pool: {len(report.qualifying_models)} model(s) "
                f"(from {report.total_user_models} catalog models)."
            )
            if report.shortlists.get(Role.EXECUTOR):
                top = report.shortlists[Role.EXECUTOR][0]
                lines.append(f"Top Executor: {top.model_id} (native_tools={top.supports_native_tools})")
        lines.append(self.spend_ledger.format_budget_report(self.config))
        return "\n".join(lines)

    async def repl(self) -> None:
        print(f"Iris Agent v{__version__} — Interactive CLI ({self.config.active_provider}:{self.config.preferred_model_id or 'auto'})")
        print(f"Key source: {self.key_source or 'MISSING'} | /help commands · /providers 28 APIs · !cmd shell · /exit quit")
        print("─" * 72)
        turn_num = 0
        while not self.should_exit:
            if self.prompt_queue and not self.paused:
                raw = self.prompt_queue.pop(0).strip()
                print(f"\n❯ You › {raw} [queued]")
            else:
                try:
                    raw = input("\n❯ You › ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nBye.")
                    break
            if not raw:
                continue
            if raw.lower() in ("exit", "quit"):
                print("Bye.")
                break
            try:
                if raw.startswith("/") or raw.startswith("!"):
                    print(await self.handle_command(raw))
                elif self.paused:
                    print("Execution is paused. Use '/pause off' to resume.")
                else:
                    turn_num += 1
                    print(f"\n─── Turn {turn_num} " + "─" * 60)
                    streamed_any = False

                    def _on_tok(chunk: str) -> None:
                        nonlocal streamed_any
                        if not streamed_any:
                            print(f"\n◆ Iris · {self.config.active_provider}:{self.config.preferred_model_id or 'auto'}")
                        streamed_any = True
                        print(chunk, end="", flush=True)

                    res = await self.run_user_turn(
                        raw,
                        on_token=_on_tok,
                        on_tool_event=lambda s: print(f"  ├─ {s.lstrip('-> ').strip()}", flush=True),
                    )
                    if streamed_any:
                        print()
                    else:
                        print(f"\n◆ Iris · {self.config.active_provider}:{self.config.preferred_model_id or 'auto'}")
                        print(res.answer)
                    print(f"  ╰─ {res.path.value} · retrieval={res.retrieval_ms:.1f}ms · steps={len(res.receipts)}")
                    if self.router.last_notice:
                        print(f"[Notice] {self.router.last_notice}")
            except (BillingFirewallError, RouterExhaustedError) as exc:
                print(f"[Blocked/Error] {exc}")


def main() -> None:
    from harness.cli.main import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
