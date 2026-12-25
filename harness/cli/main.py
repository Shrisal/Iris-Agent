"""Top-level `iris` CLI subcommand dispatcher (Hermes-compatible structure)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from harness import __version__
from harness.cli.app import HarnessApp
from harness.config.env_loader import save_env_secret
from harness.config.manager import ConfigManager


def _run_setup(args: argparse.Namespace) -> int:
    cm = ConfigManager()
    cm.ensure_dirs()
    if args.non_interactive:
        if args.api_key:
            save_env_secret("OPENROUTER_API_KEY", args.api_key, cm.env_path)
        if args.model:
            cm.set("model.default", args.model, save=False)
        if args.max_input_price is not None:
            cm.set("budget.max_input_price_per_million", float(args.max_input_price), save=False)
        if args.max_output_price is not None:
            cm.set("budget.max_output_price_per_million", float(args.max_output_price), save=False)
        if args.daily_cap is not None:
            cm.set("budget.daily_cap_usd", float(args.daily_cap), save=False)
        if args.ollama is not None:
            cm.set("providers.ollama.enabled", bool(args.ollama), save=False)
        if args.skin:
            cm.set("display.skin", args.skin, save=False)
        cm.save()
        print(f"Configured Iris Agent at {cm.config_path}")
        return 0

    print(f"Iris Agent v{__version__} Setup Wizard")
    print(f"Config home: {cm.home}")
    key = input("OpenRouter API key (leave blank to keep current): ").strip()
    if key:
        save_env_secret("OPENROUTER_API_KEY", key, cm.env_path)
        print(f"Saved key to {cm.env_path}")
    default_m = input(f"Default model [{cm.get('model.default', 'auto')}]: ").strip()
    if default_m:
        cm.set("model.default", default_m, save=False)
    daily_s = input(f"Daily budget cap USD [{cm.get('budget.daily_cap_usd', 0.25)}]: ").strip()
    if daily_s:
        cm.set("budget.daily_cap_usd", float(daily_s), save=False)
    ollama_s = input(f"Enable local Ollama fallback? (y/N) [{'y' if cm.get('providers.ollama.enabled') else 'n'}]: ").strip().lower()
    if ollama_s in ("y", "yes", "true"):
        cm.set("providers.ollama.enabled", True, save=False)
    elif ollama_s in ("n", "no", "false"):
        cm.set("providers.ollama.enabled", False, save=False)
    cm.save()
    print(f"\nSetup complete! Saved {cm.config_path}")
    return 0


def _run_config(args: argparse.Namespace) -> int:
    cm = ConfigManager()
    action = (args.action or "show").lower()
    if action == "show":
        print(cm.show().rstrip())
        return 0
    if action == "path":
        print(cm.path())
        return 0
    if action == "check":
        issues = cm.check()
        if not issues:
            print("Config OK (no issues found).")
            return 0
        for issue in issues:
            print(f"[WARN] {issue}")
        return 1
    if action == "get":
        if not args.key:
            print("Usage: iris config get <section.key>", file=sys.stderr)
            return 2
        print(cm.get(args.key))
        return 0
    if action == "set":
        if not args.key or args.value is None:
            print("Usage: iris config set <section.key> <value>", file=sys.stderr)
            return 2
        val = cm.set(args.key, args.value)
        print(f"{args.key} = {val!r}")
        return 0
    if action == "edit":
        cm.save() if not cm.config_path.is_file() else None
        editor = os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "vi")
        subprocess.run([editor, str(cm.config_path)], check=False)
        return 0
    print(f"Unknown config action '{action}'. Use show|get|set|edit|path|check.", file=sys.stderr)
    return 2


def _run_doctor(args: argparse.Namespace | None = None) -> int:
    from harness.router.local_tuner import apply_tuning_to_config, detect_hardware, format_doctor_hardware_report

    app = HarnessApp()
    issues = app.config_manager.check()
    hw = detect_hardware(probe_servers=True)
    print(f"Iris Agent v{__version__} Doctor")
    print(f"  Python:        {sys.version.split()[0]}")
    print(f"  IRIS_HOME:     {app.config_manager.home}")
    print(f"  Config file:   {app.config_manager.config_path} ({'present' if app.config_manager.config_path.is_file() else 'defaults'})")
    print(f"  API key:       {app.key_source or 'MISSING (set OPENROUTER_API_KEY in ~/.iris/.env)'}")
    print(f"  Skills found:  {len(app.list_all_skills())}")
    print(format_doctor_hardware_report(hw))
    if args is not None and getattr(args, "tune", False):
        applied = apply_tuning_to_config(app.config_manager, hw)
        print(f"  Applied tuning: {json.dumps(applied)}")
    print(f"  Config issues: {len(issues)}")
    for i in issues:
        print(f"    - {i}")
    return 1 if issues else 0


def _run_gateway(args: argparse.Namespace) -> int:
    from harness.gateway.service import GatewayServiceManager

    mgr = GatewayServiceManager(iris_home=ConfigManager().home)
    action = (args.gateway_action or "status").lower()
    if action == "setup":
        print(mgr.setup_summary())
        return 0
    if action == "status":
        print(json.dumps(mgr.status(), indent=2))
        return 0
    if action == "start":
        res = mgr.start_daemon()
        print(json.dumps(res, indent=2))
        return 0
    if action == "stop":
        res = mgr.stop_daemon()
        print(json.dumps(res, indent=2))
        return 0
    if action == "run":
        asyncio.run(mgr.run_foreground(host=args.host, port=args.port))
        return 0
    if action == "send":
        if not args.platform or not args.target or not args.text:
            print("Usage: iris gateway send <platform> <target> <text>", file=sys.stderr)
            return 2
        res = asyncio.run(mgr.send_message(args.platform, args.target, args.text))
        print(json.dumps(res, indent=2))
        return 0
    print(f"Unknown gateway action '{action}'.", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iris",
        description="Iris Agent — token-efficient multi-model AI agent harness.",
    )
    parser.add_argument("--version", "-V", action="store_true", help="Show version and exit")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # chat (default)
    p_chat = sub.add_parser("chat", help="Start interactive chat or run a single prompt")
    p_chat.add_argument("-p", "--prompt", default="", help="Run a single prompt non-interactively")
    p_chat.add_argument("-m", "--model", default=None, help="Model override for this session")
    p_chat.add_argument("-w", "--workspace", default=None, help="Workspace directory")
    p_chat.add_argument("--session", default=None, help="Resume or specify session ID")
    p_chat.add_argument("--tui", action="store_true", default=None, help="Force rich terminal UI")
    p_chat.add_argument("--no-tui", action="store_true", help="Use plain streaming REPL")
    p_chat.add_argument("--approval", default=None, choices=["auto-safe", "smart", "manual", "strict-ci", "strict", "normal", "yolo"])
    p_chat.add_argument("--sandbox", default=None, choices=["local", "docker", "wsl2", "ssh", "modal", "e2b"])
    p_chat.add_argument("--budget", default=None, choices=["standard", "high", "unlimited"])
    p_chat.add_argument("--voice", action="store_true", help="Show voice I/O readiness on startup")

    # setup
    p_setup = sub.add_parser("setup", help="Interactive setup wizard")
    p_setup.add_argument("section", nargs="?", default="", help="Optional setup section")
    p_setup.add_argument("--non-interactive", action="store_true", help="Configure via flags without prompts")
    p_setup.add_argument("--api-key", default=None)
    p_setup.add_argument("--model", default=None)
    p_setup.add_argument("--max-input-price", type=float, default=None)
    p_setup.add_argument("--max-output-price", type=float, default=None)
    p_setup.add_argument("--daily-cap", type=float, default=None)
    p_setup.add_argument("--ollama", action="store_true", default=None)
    p_setup.add_argument("--skin", default=None)

    # config
    p_cfg = sub.add_parser("config", help="Manage ~/.iris/config.yaml")
    p_cfg.add_argument("action", nargs="?", default="show", choices=["show", "get", "set", "edit", "path", "check"])
    p_cfg.add_argument("key", nargs="?", default=None)
    p_cfg.add_argument("value", nargs="?", default=None)

    # model
    p_model = sub.add_parser("model", help="View or switch active model (supports <provider>:<model>)")
    p_model.add_argument("target", nargs="?", default="")

    # provider / providers
    p_prov = sub.add_parser("provider", aliases=["providers"], help="List providers, switch active provider, or save a provider API key")
    p_prov.add_argument("action", nargs="?", default="list", choices=["list", "set", "set-key"])
    p_prov.add_argument("provider_name", nargs="?", default="")
    p_prov.add_argument("value", nargs="?", default="")
    p_prov.add_argument("--global", dest="persist", action="store_true", help="Persist selection to config.yaml")

    # sessions
    p_sess = sub.add_parser("sessions", help="List, show, export, or delete saved sessions")
    p_sess.add_argument("action", nargs="?", default="list", choices=["list", "show", "export", "delete"])
    p_sess.add_argument("session_id", nargs="?", default=None)

    # skills
    p_sk = sub.add_parser("skills", help="List, inspect, search, or import SKILL.md playbooks")
    p_sk.add_argument("action", nargs="?", default="list", choices=["list", "show", "search", "import-hermes"])
    p_sk.add_argument("skill_arg", nargs="?", default="")

    # tools
    p_tools = sub.add_parser("tools", help="List registered tools")
    p_tools.add_argument("action", nargs="?", default="list")

    # mcp
    p_mcp = sub.add_parser("mcp", help="Manage zero-bloat lazy MCP servers")
    p_mcp.add_argument("action", nargs="?", default="list", choices=["list", "add", "remove", "test", "import", "catalog", "install"])
    p_mcp.add_argument("mcp_name", nargs="?", default="")
    p_mcp.add_argument("mcp_target", nargs="*", default=[])
    p_mcp.add_argument("--transport", default="", choices=["", "stdio", "http", "sse"])
    p_mcp.add_argument("--env-allow", action="append", default=[], help="Allowlist parent env var for stdio server")
    p_mcp.add_argument("--source", default=None, help="Explicit config file for `mcp import`")

    # status / doctor / usage / insights / backup / import-hermes / migrate / version
    sub.add_parser("status", help="Show agent status summary")
    p_doc = sub.add_parser("doctor", aliases=["verify"], help="Verify environment, GPU/VRAM tuning, config, and API key")
    p_doc.add_argument("--tune", action="store_true", help="Auto-write VRAM-safe num_ctx & fold threshold to config.yaml")
    sub.add_parser("usage", aliases=["insights"], help="Show token usage and budget report")

    # acp (IDE Agent Client Protocol server)
    p_acp = sub.add_parser("acp", help="Start Agent Client Protocol (ACP) server for IDEs")
    p_acp.add_argument("--http", action="store_true", help="Serve HTTP JSON-RPC instead of stdio")
    p_acp.add_argument("--host", default="127.0.0.1")
    p_acp.add_argument("--port", type=int, default=8790)
    p_acp.add_argument("-w", "--workspace", default=None)
    p_acp.add_argument("-m", "--model", default=None)

    # ui (featherweight local/mobile Web dashboard)
    p_ui = sub.add_parser("ui", help="Start local/mobile Web dashboard (zero-Electron)")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8788)
    p_ui.add_argument("--token", default="", help="Optional Bearer/?token= auth for LAN/Tailscale access")
    p_ui.add_argument("--qr", action="store_true", help="Display mobile/LAN QR pairing card")
    p_ui.add_argument("-w", "--workspace", default=None)

    # desktop (zero-Electron native window wrapper)
    p_desk = sub.add_parser("desktop", help="Open lightweight native OS WebView window wrapping iris ui")
    p_desk.add_argument("--port", type=int, default=8788)

    # plugin (commit-pinned plugin registry + 26 built-ins + agentskills.io)
    p_plug = sub.add_parser("plugin", aliases=["plugins"], help="Manage commit-pinned lazy plugins & agentskills.io packages")
    p_plug.add_argument("plugin_action", nargs="?", default="list", choices=["list", "search", "catalog", "install", "remove", "verify", "install-skill"])
    p_plug.add_argument("plugin_arg", nargs="?", default="")
    p_plug.add_argument("--commit", default="")

    # trace (RL / fine-tuning trajectory exporter)
    p_tr = sub.add_parser("trace", help="Export secret-redacted trajectories to SFT/ShareGPT/DPO/Atropos JSONL")
    p_tr.add_argument("trace_action", nargs="?", default="export", choices=["export"])
    p_tr.add_argument("--format", dest="trace_fmt", default="openai-sft", choices=["openai-sft", "sharegpt", "dpo", "atropos"])
    p_tr.add_argument("--out", default="iris_traces.jsonl")

    # security-check (<3s self-audit)
    sub.add_parser("security-check", help="Run <3s containment, secret-scrubbing, SSRF, injection & billing self-audit")

    # benchmark (CI receipt verification)
    p_bm = sub.add_parser("benchmark", help="Benchmark utilities & cryptographic receipt verification")
    p_bm.add_argument("bench_action", nargs="?", default="verify-receipts", choices=["verify-receipts"])

    # auth (Google OAuth / ADC / API key + OS Keychain set)
    p_auth = sub.add_parser("auth", help="Manage provider auth (Google OAuth/ADC & OS Keychain)")
    p_auth.add_argument("auth_provider", choices=["google", "set"])
    p_auth.add_argument("auth_action", nargs="?", default="status")
    p_auth.add_argument("auth_secret", nargs="?", default="")
    p_auth.add_argument("--api-key", default="")
    p_auth.add_argument("--access-token", default="")
    p_auth.add_argument("--adc-path", default="")
    p_auth.add_argument("--hint", default="")

    # evolve & export-hermes
    p_ev = sub.add_parser("evolve", help="Draft candidate skills, prune stale memory, and graduate CompiledTools")
    p_ev.add_argument("--draft", action="store_true")
    p_ev.add_argument("--prune", action="store_true")
    p_ev.add_argument("--graduate", default="")
    p_ev.add_argument("--successes", type=int, default=3)

    p_exp = sub.add_parser("export-hermes", help="Export Iris SKILL.md playbooks to ~/.hermes/skills")
    p_exp.add_argument("--dest", default="")

    # cron (budget-capped natural-language scheduler)
    p_cron = sub.add_parser("cron", help="Manage budget-capped natural-language scheduled jobs")
    p_cron.add_argument(
        "cron_action",
        nargs="?",
        default="list",
        choices=["list", "add", "remove", "run", "tick", "daemon", "install", "uninstall", "history"],
    )
    p_cron.add_argument("job_name", nargs="?", default="")
    p_cron.add_argument("--schedule", default="", help="5-field cron or phrase like 'every weekday at 8:30am'")
    p_cron.add_argument("--prompt", default="", help="Prompt to run on schedule")
    p_cron.add_argument("--max-usd", type=float, default=0.03, help="Hard per-run SpendLedger cap in USD")
    p_cron.add_argument("--delivery", default="inbox", choices=["inbox", "telegram", "slack", "discord", "webhook"])
    p_cron.add_argument("--target", default="", help="Gateway target ID for non-inbox delivery")
    p_cron.add_argument("-w", "--workspace", default=None)
    p_cron.add_argument("--dry-run", action="store_true")
    p_cron.add_argument("--interval", type=float, default=30.0)

    p_bk = sub.add_parser("backup", help="Create, list, or restore config/state backups")
    p_bk.add_argument("action", nargs="?", default="create", choices=["create", "list", "restore"])
    p_bk.add_argument("label", nargs="?", default="")

    p_imp = sub.add_parser("import-hermes", aliases=["migrate"], help="Import config & skills from ~/.hermes")
    p_imp.add_argument("--source", default=None, help="Path to Hermes home (default ~/.hermes)")

    sub.add_parser("version", help="Show Iris Agent version")

    # gateway
    p_gw = sub.add_parser("gateway", help="Manage messaging gateway (Telegram, Slack, Discord, HTTP)")
    p_gw.add_argument("gateway_action", nargs="?", default="status", choices=["setup", "run", "start", "stop", "status", "send"])
    p_gw.add_argument("platform", nargs="?", default=None)
    p_gw.add_argument("target", nargs="?", default=None)
    p_gw.add_argument("text", nargs="?", default=None)
    p_gw.add_argument("--host", default=None)
    p_gw.add_argument("--port", type=int, default=None)

    return parser


def _known_commands() -> set[str]:
    return {
        "chat",
        "setup",
        "config",
        "model",
        "provider",
        "providers",
        "sessions",
        "skills",
        "mcp",
        "acp",
        "ui",
        "desktop",
        "plugin",
        "plugins",
        "trace",
        "benchmark",
        "security-check",
        "auth",
        "evolve",
        "export-hermes",
        "cron",
        "tools",
        "status",
        "doctor",
        "verify",
        "usage",
        "insights",
        "backup",
        "import-hermes",
        "migrate",
        "version",
        "gateway",
        "-h",
        "--help",
        "-V",
        "--version",
    }


def _run_ui(args: argparse.Namespace) -> int:
    from harness.ui.desktop import render_pairing_qr
    from harness.ui.server import IrisWebUI

    ws = Path(args.workspace).expanduser() if args.workspace else None
    app = HarnessApp(workspace_dir=ws)
    ui = IrisWebUI(app, host=args.host, port=args.port, auth_token=args.token)
    if getattr(args, "qr", False):
        tok_q = f"?token={args.token}" if args.token else ""
        print(render_pairing_qr(f"http://{args.host}:{args.port}/{tok_q}"))
    asyncio.run(ui.serve_forever())
    return 0


def _run_plugin(args: argparse.Namespace) -> int:
    from harness.plugins.manager import PluginManager

    cm = ConfigManager()
    pm = PluginManager(cm.home)
    act = args.plugin_action
    try:
        if act in ("list", "catalog"):
            items = pm.list_plugins()
            for p in items:
                print(f"- {p['name']:20s} [{p['category']:12s}] ({p['source']}) {p['description']}")
            return 0
        if act == "search":
            for p in pm.search(args.plugin_arg):
                print(f"- {p['name']:20s} [{p['category']:12s}] {p['description']}")
            return 0
        if act == "install":
            m = pm.install_local_plugin(args.plugin_arg, commit_sha=args.commit)
            print(json.dumps(m.to_dict(), indent=2))
            return 0
        if act == "install-skill":
            res = pm.install_agentskill(args.plugin_arg, commit_sha=args.commit)
            print(json.dumps(res, indent=2))
            return 0
        if act == "remove":
            ok = pm.remove_plugin(args.plugin_arg)
            print(f"Removed '{args.plugin_arg}'." if ok else f"Plugin '{args.plugin_arg}' not found.")
            return 0 if ok else 1
        if act == "verify":
            res = pm.verify_lockfile()
            print(json.dumps(res, indent=2))
            return 0 if res["ok"] else 1
    finally:
        pm.close()
    return 0


def _run_trace(args: argparse.Namespace) -> int:
    from harness.telemetry.trace_export import TraceExporter

    app = HarnessApp()
    exp = TraceExporter(app.store)
    res = exp.export(args.trace_fmt, args.out)
    print(json.dumps(res, indent=2))
    return 0


def _run_auth(args: argparse.Namespace) -> int:
    from harness.router.google_auth import clear_google_auth, detect_google_auth, save_google_auth
    from harness.security.keychain import KeychainStore

    cm = ConfigManager()
    if args.auth_provider == "set":
        if not args.auth_action or not args.auth_secret:
            print("Usage: iris auth set <ENV_NAME> <SECRET>", file=sys.stderr)
            return 2
        res = KeychainStore(cm.env_path).set_secret(args.auth_action, args.auth_secret)
        print(json.dumps(res, indent=2))
        return 0
    act = args.auth_action
    if act == "status":
        print(json.dumps(detect_google_auth(cm.home).to_dict(), indent=2))
        return 0
    if act == "login":
        path = save_google_auth(
            cm.home,
            api_key=args.api_key,
            access_token=args.access_token,
            adc_path=args.adc_path,
            account_hint=args.hint,
        )
        print(f"Saved Google auth to {path}")
        return 0
    if act == "logout":
        ok = clear_google_auth(cm.home)
        print("Cleared saved Google auth." if ok else "No saved Google auth found.")
        return 0
    return 0


def _run_evolve(args: argparse.Namespace) -> int:
    from harness.knowledge.evolve import SkillEvolutionEngine

    app = HarnessApp()
    evo = SkillEvolutionEngine(app.store, app.config_manager.skills_dir, app.config.compiled_tools_dir)
    out: dict[str, Any] = {}
    do_all = not (args.draft or args.prune or args.graduate)
    if args.draft or do_all:
        out["drafted"] = [str(p) for p in evo.draft_from_pitfalls()]
    if args.prune or do_all:
        out["pruned"] = evo.prune_stale()
    if args.graduate:
        out["graduated"] = evo.graduate_skill(args.graduate, success_count=args.successes)
    print(json.dumps(out, indent=2))
    return 0


def _run_export_hermes(args: argparse.Namespace) -> int:
    from harness.knowledge.evolve import SkillEvolutionEngine

    app = HarnessApp()
    evo = SkillEvolutionEngine(app.store, app.config_manager.skills_dir, app.config.compiled_tools_dir)
    dest = Path(args.dest).expanduser() if args.dest else None
    exported = evo.export_hermes_skills(dest)
    print(json.dumps({"exported": exported}, indent=2))
    return 0


def _run_acp(args: argparse.Namespace) -> int:
    from harness.acp.server import ACPHttpServer, ACPServer

    ws = Path(args.workspace).expanduser() if args.workspace else None
    app = HarnessApp(workspace_dir=ws, model_override=args.model)
    server = ACPServer(app)
    if args.http:
        asyncio.run(ACPHttpServer(server, host=args.host, port=args.port).serve_forever())
    else:
        asyncio.run(server.run_stdio())
    return 0


def _run_cron(args: argparse.Namespace) -> int:
    from harness.cron.os_scheduler import OSSchedulerManager
    from harness.cron.runner import CronRunner
    from harness.cron.store import CronStore

    cm = ConfigManager()
    store = CronStore(cm.home / "cron.db")
    runner = CronRunner(store, cm.home)
    act = args.cron_action
    try:
        if act == "list":
            jobs = store.list_jobs()
            if not jobs:
                print("No scheduled jobs configured.")
                return 0
            for j in jobs:
                print(
                    f"- {j.name} [{j.schedule_expr}] cap=${j.max_run_usd:.4f} "
                    f"delivery={j.delivery} enabled={j.enabled} last={j.last_status or 'never'}"
                )
            return 0
        if act == "add":
            if not args.job_name or not args.schedule or not args.prompt:
                print("Usage: iris cron add <name> --schedule \"<when>\" --prompt \"<prompt>\"", file=sys.stderr)
                return 2
            ws = Path(args.workspace).expanduser() if args.workspace else Path.cwd()
            job = store.add_job(
                name=args.job_name,
                schedule_expr=args.schedule,
                prompt=args.prompt,
                workspace_dir=ws,
                max_run_usd=args.max_usd,
                delivery=args.delivery,
                delivery_target=args.target,
            )
            print(f"Scheduled '{job.name}' ({job.cron_expr or 'one-shot'}) cap=${job.max_run_usd:.4f} -> {job.delivery}")
            return 0
        if act == "remove":
            ok = store.remove_job(args.job_name)
            print(f"Removed '{args.job_name}'." if ok else f"Job '{args.job_name}' not found.")
            return 0 if ok else 1
        if act == "run":
            job = store.get_job(args.job_name)
            if job is None:
                print(f"Job '{args.job_name}' not found.", file=sys.stderr)
                return 1
            rec = asyncio.run(runner.run_job(job))
            print(json.dumps({"run_id": rec.run_id, "status": rec.status, "cost_usd": rec.cost_usd, "summary": rec.summary}, indent=2))
            return 0 if rec.status == "ok" else 1
        if act == "tick":
            recs = asyncio.run(runner.tick())
            print(f"Executed {len(recs)} due job(s).")
            return 0
        if act == "daemon":
            asyncio.run(runner.run_daemon(interval_sec=args.interval))
            return 0
        if act == "install":
            print(json.dumps(OSSchedulerManager().install(dry_run=bool(args.dry_run)), indent=2))
            return 0
        if act == "uninstall":
            print(json.dumps(OSSchedulerManager().uninstall(dry_run=bool(args.dry_run)), indent=2))
            return 0
        if act == "history":
            runs = store.list_runs(limit=20)
            if not runs:
                print("No cron run history yet.")
                return 0
            for r in runs:
                print(f"- [{r.status}] {r.run_id} job={r.job_id} cost=${r.cost_usd:.6f} tok={r.prompt_tokens}")
            return 0
    finally:
        store.close()
    return 0


def _run_mcp(args: argparse.Namespace, app: HarnessApp) -> int:
    from harness.mcp.config import MCPServerConfig, import_external_mcp_configs

    act = args.action
    if act == "list":
        print(asyncio.run(app.handle_command("/mcp list")))
        return 0
    if act == "add":
        if not args.mcp_name or not args.mcp_target:
            print("Usage: iris mcp add <name> <url-or-command> [args...]", file=sys.stderr)
            return 2
        first = args.mcp_target[0]
        is_url = first.startswith(("http://", "https://"))
        transport = args.transport or (("sse" if "/sse" in first.lower() else "http") if is_url else "stdio")
        cfg = MCPServerConfig(
            name=args.mcp_name,
            transport=transport,
            command="" if is_url else first,
            args=[] if is_url else list(args.mcp_target[1:]),
            url=first if is_url else "",
            env_allowlist=list(args.env_allow or []),
        )
        path = app.mcp_config_store.add_server(cfg)
        print(f"Added MCP server '{cfg.name}' ({cfg.transport}) to {path}")
        return 0
    if act == "remove":
        if not args.mcp_name:
            print("Usage: iris mcp remove <name>", file=sys.stderr)
            return 2
        ok = app.mcp_config_store.remove_server(args.mcp_name)
        app.mcp_index.remove_server(args.mcp_name)
        print(f"Removed '{args.mcp_name}'." if ok else f"MCP server '{args.mcp_name}' not found.")
        return 0 if ok else 1
    if act == "test":
        if not args.mcp_name:
            print("Usage: iris mcp test <name>", file=sys.stderr)
            return 2
        res = asyncio.run(app.mcp_manager.test_server(args.mcp_name))
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if act == "catalog":
        from harness.mcp.catalog import search_mcp_catalog

        for item in search_mcp_catalog(args.mcp_name):
            print(f"- {item['slug']:16s} [{item['transport']}] {item['desc']}")
        return 0
    if act == "install":
        from harness.mcp.catalog import build_config_from_catalog

        cfg = build_config_from_catalog(args.mcp_name)
        if cfg is None:
            print(f"Unknown MCP catalog slug '{args.mcp_name}'. Run `iris mcp catalog`.", file=sys.stderr)
            return 1
        path = app.mcp_config_store.add_server(cfg)
        print(f"Installed MCP server '{cfg.name}' ({cfg.transport}) to {path}")
        return 0
    if act == "import":
        imported, sources = import_external_mcp_configs(args.source)
        if not imported:
            print("No MCP servers found in external configs (Claude Desktop, Cursor, VS Code, Hermes).")
            return 0
        existing = app.mcp_config_store.load()
        existing.update(imported)
        out_path = app.mcp_config_store.save(existing)
        print(f"Imported {len(imported)} MCP server(s) from {sources} -> {out_path}")
        return 0
    return 0


def _launch_chat(app: HarnessApp, *, use_tui: bool | None = None, no_tui: bool = False) -> None:
    cfg_tui = bool(app.config_manager.get("display.tui", True))
    want_tui = (not no_tui) and (use_tui if use_tui is not None else cfg_tui)
    if want_tui and sys.stdin.isatty() and sys.stdout.isatty():
        try:
            from harness.cli.tui import IrisTUI

            asyncio.run(IrisTUI(app).run())
            return
        except ImportError:
            pass
    asyncio.run(app.repl())


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)

    # Backward compatibility: `harness "/models"` or `iris "fix this bug"`
    if raw_args and raw_args[0] not in _known_commands():
        app = HarnessApp()
        if raw_args[0].startswith("/") or raw_args[0].startswith("!"):
            print(asyncio.run(app.handle_command(" ".join(raw_args))))
            return 0
        res = asyncio.run(app.engine.run_task(" ".join(raw_args), run_librarian=True, await_librarian=True))
        print(res.answer)
        print("\n" + app.telemetry.format_report())
        return 0

    parser = build_parser()
    args = parser.parse_args(raw_args)

    if args.version or args.command == "version":
        print(f"Iris Agent v{__version__}")
        return 0

    if args.command is None:
        app = HarnessApp()
        _launch_chat(app)
        return 0

    if args.command == "chat":
        ws = Path(args.workspace).expanduser() if args.workspace else None
        app = HarnessApp(workspace_dir=ws, session_id=args.session, model_override=args.model)
        if getattr(args, "budget", None) == "unlimited":
            app.config.unlimited_budget = True
            app.config.single_task_cap_usd = 100.0
            app.config.daily_cap_usd = 1_000.0
            app.config.monthly_hard_cap_usd = 10_000.0
        elif getattr(args, "budget", None) == "high":
            app.config.single_task_cap_usd = 1.0
            app.config.daily_cap_usd = 10.0
            app.config.monthly_hard_cap_usd = 100.0
        if args.session:
            app.load_session(args.session)
        if args.prompt:
            res = asyncio.run(app.run_user_turn(args.prompt))
            print(res.answer)
            return 0
        _launch_chat(app, use_tui=args.tui, no_tui=bool(args.no_tui))
        return 0

    if args.command == "setup":
        return _run_setup(args)
    if args.command == "config":
        return _run_config(args)
    if args.command in ("doctor", "verify"):
        return _run_doctor(args)
    if args.command == "acp":
        return _run_acp(args)
    if args.command == "ui":
        return _run_ui(args)
    if args.command == "desktop":
        from harness.ui.desktop import launch_desktop_window

        print(f"Launching Iris Desktop window -> {launch_desktop_window(f'http://127.0.0.1:{args.port}/')}")
        return 0
    if args.command in ("plugin", "plugins"):
        return _run_plugin(args)
    if args.command == "trace":
        return _run_trace(args)
    if args.command == "benchmark":
        from benchmarks.verify_receipts import verify_receipts

        res = verify_receipts()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.command == "security-check":
        from harness.security.audit import run_security_self_audit

        res = run_security_self_audit(Path.cwd())
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.command == "auth":
        return _run_auth(args)
    if args.command == "evolve":
        return _run_evolve(args)
    if args.command == "export-hermes":
        return _run_export_hermes(args)
    if args.command == "cron":
        return _run_cron(args)
    if args.command == "gateway":
        return _run_gateway(args)

    if args.command in ("import-hermes", "migrate"):
        cm = ConfigManager()
        src = Path(args.source).expanduser() if args.source else None
        res = cm.import_from_hermes(src)
        print(json.dumps(res, indent=2))
        return 0

    app = HarnessApp()
    if args.command in ("provider", "providers"):
        from harness.router.providers import get_provider

        if args.action == "set-key":
            pdef = get_provider(args.provider_name)
            if pdef is None or not pdef.api_key_env_vars or not args.value:
                print("Usage: iris provider set-key <provider> <api_key>", file=sys.stderr)
                return 2
            cm = ConfigManager()
            save_env_secret(pdef.api_key_env_vars[0], args.value, cm.env_path)
            print(f"Saved {pdef.api_key_env_vars[0]} to {cm.env_path}")
            return 0
        app = HarnessApp()
        cmd_parts = ["/providers", args.action]
        if args.provider_name:
            cmd_parts.append(args.provider_name)
        if args.value:
            cmd_parts.append(args.value)
        if args.persist:
            cmd_parts.append("--global")
        print(asyncio.run(app.handle_command(" ".join(cmd_parts))))
        return 0
    if args.command == "model":
        out = asyncio.run(app.handle_command(f"/model {args.target}".strip()))
        print(out)
        return 0
    if args.command == "status":
        print(asyncio.run(app.handle_command("/status")))
        return 0
    if args.command in ("usage", "insights"):
        print(asyncio.run(app.handle_command("/usage")))
        return 0
    if args.command == "tools":
        print(asyncio.run(app.handle_command(f"/tools {args.action}")))
        return 0
    if args.command == "skills":
        cmd_s = f"/skills {args.action} {args.skill_arg}".strip()
        print(asyncio.run(app.handle_command(cmd_s)))
        return 0
    if args.command == "mcp":
        return _run_mcp(args, app)
    if args.command == "sessions":
        if args.action == "export" and args.session_id:
            if app.load_session(args.session_id):
                p = app.save_session(app.config.workspace_dir / f"{args.session_id}.md")
                print(f"Exported to {p}")
                return 0
            print(f"Session '{args.session_id}' not found.", file=sys.stderr)
            return 1
        cmd_s = f"/sessions {args.action} {args.session_id or ''}".strip()
        print(asyncio.run(app.handle_command(cmd_s)))
        return 0
    if args.command == "backup":
        cmd_s = f"/backup {args.action} {args.label}".strip()
        print(asyncio.run(app.handle_command(cmd_s)))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
