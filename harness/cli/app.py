"""Minimal streaming-style CLI & REPL decoupled from the harness engine.

Supports normal prompts plus inspection commands:
  /models, /model, /context, /usage, /knowledge, /pitfalls, /skills, /preflight, /exit
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from harness.config.env_loader import load_api_key
from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.redactor import DEFAULT_REDACTOR
from harness.context.session import SessionThread
from harness.core.engine import HarnessEngine
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever, Librarian
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore
from harness.router.firewall import BillingFirewallError
from harness.router.models import Role
from harness.router.router import AdaptiveModelRouter, RouterExhaustedError
from harness.telemetry.spend_ledger import SpendLedger
from harness.telemetry.tracker import TelemetryTracker


class HarnessApp:
    """Wires config, router, knowledge layers, and engine for CLI interaction."""

    def __init__(self, workspace_dir: Path | None = None) -> None:
        self.config = HarnessConfig(workspace_dir=workspace_dir or Path.cwd())
        self.api_key, self.key_source = load_api_key(self.config.workspace_dir, redactor=DEFAULT_REDACTOR)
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
        self.session = SessionThread()
        self.engine = HarnessEngine(
            self.config,
            self.router,
            obs_cache=self.obs_cache,
            telemetry=self.telemetry,
            knowledge_retriever=self.retriever,
            librarian=self.librarian,
            redactor=DEFAULT_REDACTOR,
            session=self.session,
        )

    async def handle_command(self, line: str) -> str:
        parts = line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/clear":
            self.session.clear()
            return "Cleared active conversation thread (Knowledge Cards kept intact)."

        if cmd == "/undo":
            restored = self.engine.undo_last_turn()
            if not restored:
                return "Nothing to undo."
            return "Restored previous turn:\n" + "\n".join(f"  - {p}" for p in restored)

        if cmd == "/learn":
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

        if cmd == "/forget":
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

        if cmd == "/model":
            if not arg:
                active = self.config.preferred_model_id or "auto"
                lines = [f"Active model: {active}"]
                if self.api_key:
                    report = await self.router.refresh_catalog()
                    lines.append("Top qualifying models:")
                    for m in report.qualifying_models[:10]:
                        lines.append(
                            f"  - {m.model_id} (in=${m.prompt_cost * 1_000_000:.3f}/1M, out=${m.completion_cost * 1_000_000:.3f}/1M)"
                        )
                return "\n".join(lines)
            if arg.lower() == "auto":
                self.config.preferred_model_id = None
                return "Model selection reset to auto (best qualifying model)."
            if not self.api_key:
                return "No API_KEY found to validate model against catalog."
            report = await self.router.refresh_catalog()
            match = next((m for m in report.qualifying_models if m.model_id == arg), None)
            if match is None:
                return f"Blocked/not found: '{arg}' is not in the qualifying pool under the current price ceiling."
            self.router.firewall.check_registry_gate(match)
            self.config.preferred_model_id = match.model_id
            return f"Switched active model to {match.model_id} (Lock 1 PASS)."
        if cmd == "/models":
            if not self.api_key:
                return "No API_KEY found in .env / ENVs/.env.txt."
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
            for note in report.notes:
                if not note.startswith("Filtered non-chat"):
                    lines.append(f"Note: {note}")
            return "\n".join(lines)

        if cmd == "/preflight":
            return await self.run_preflight()

        if cmd == "/budget":
            return self.spend_ledger.format_budget_report(self.config)

        if cmd == "/usage":
            return self.telemetry.format_report() + "\n---\n" + self.spend_ledger.format_budget_report(self.config)

        if cmd == "/context":
            ids = self.obs_cache.list_ids()
            return (
                f"Mounted tool groups: {sorted(self.engine.registry.mounted_groups())}\n"
                f"Cached observations: {len(ids)} ({', '.join(ids[:10])})\n"
                f"Folded tokens saved: {self.engine.folder.total_tokens_saved_est}"
            )

        if cmd == "/knowledge":
            cards = self.cards.list_cards()
            if not cards:
                return "No Briefing Cards stored yet."
            return "\n".join(f"- [{c.scope}] {c.title} (conf={c.confidence:.2f})" for c in cards)

        if cmd == "/pitfalls":
            items = self.pitfalls.list_pitfalls()
            if not items:
                return "No Pitfalls recorded yet."
            return "\n".join(f"- [{p.scope}] {p.title}" for p in items)

        if cmd == "/skills":
            self.skills.discover()
            idx = self.skills.get_index_text()
            return idx or "No SKILL.md playbooks found."

        return "Unknown command. Available: /models, /model, /undo, /clear, /learn, /forget, /preflight, /budget, /usage, /context, /knowledge, /pitfalls, /skills, /exit"

    async def run_preflight(self) -> str:
        lines = [
            f"Ceiling=${self.config.max_input_price_per_million:.2f}/${self.config.max_output_price_per_million:.2f} per 1M",
            f"API key source: {self.key_source or 'MISSING'} (redactor secrets: {DEFAULT_REDACTOR.registered_count})",
        ]
        # Verify Lock 1 blocks an over-ceiling paid model ($15/1M)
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
        print("Iris Agent — Interactive CLI")
        print(f"Key source: {self.key_source or 'MISSING'} | Commands: /model /undo /clear /learn /forget /models /preflight /budget /usage /context /knowledge /pitfalls /skills /exit")
        while True:
            try:
                raw = input("\nharness> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break
            if not raw:
                continue
            if raw.lower() in ("/exit", "/quit", "exit", "quit"):
                print("Bye.")
                break
            try:
                if raw.startswith("/"):
                    print(await self.handle_command(raw))
                else:
                    streamed_any = False

                    def _on_tok(chunk: str) -> None:
                        nonlocal streamed_any
                        streamed_any = True
                        print(chunk, end="", flush=True)

                    res = await self.engine.run_task(
                        raw,
                        run_librarian=True,
                        await_librarian=False,
                        on_token=_on_tok,
                        on_tool_event=lambda s: print(s, flush=True),
                    )
                    if streamed_any:
                        print()
                    else:
                        print(res.answer)
                    print(f"[{res.path.value} | retrieval={res.retrieval_ms:.1f}ms | steps={len(res.receipts)}]")
                    if self.router.last_notice:
                        print(f"[Notice] {self.router.last_notice}")
            except (BillingFirewallError, RouterExhaustedError) as exc:
                print(f"[Blocked/Error] {exc}")


def main() -> None:
    app = HarnessApp()
    args = sys.argv[1:]
    if args and args[0].startswith("/"):
        print(asyncio.run(app.handle_command(" ".join(args))))
    elif args:
        res = asyncio.run(app.engine.run_task(" ".join(args), run_librarian=True, await_librarian=True))
        print(res.answer)
        print("\n" + app.telemetry.format_report())
    else:
        asyncio.run(app.repl())


if __name__ == "__main__":
    main()
