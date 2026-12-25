"""Centralized slash command registry shared across CLI, TUI, and Gateway."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CommandDef:
    """Definition of a single slash command."""

    name: str
    description: str
    category: str
    aliases: tuple[str, ...] = ()
    args_hint: str = ""
    subcommands: tuple[str, ...] = ()
    cli_only: bool = False


COMMAND_REGISTRY: tuple[CommandDef, ...] = (
    # Session
    CommandDef("new", "Start a new session (fresh history & session ID)", "Session", aliases=("reset",), args_hint="[name]"),
    CommandDef("clear", "Clear screen and start a new session", "Session"),
    CommandDef("history", "Show conversation history", "Session"),
    CommandDef("save", "Export the current conversation to JSON or Markdown", "Session", args_hint="[path]"),
    CommandDef("retry", "Retry the last user message", "Session"),
    CommandDef("undo", "Revert the previous turn's file changes", "Session", args_hint="[N]"),
    CommandDef("rollback", "List or restore filesystem checkpoints", "Session", args_hint="[list|N]"),
    CommandDef("title", "Set a title for the current session", "Session", args_hint="[name]"),
    CommandDef(
        "sessions",
        "List, load, or delete saved sessions",
        "Session",
        aliases=("resume",),
        args_hint="[list|load <id>|delete <id>]",
        subcommands=("list", "load", "delete"),
    ),
    CommandDef("branch", "Branch the current session into a new session ID", "Session", aliases=("fork",), args_hint="[name]"),
    CommandDef(
        "worktree",
        "Show, list, create, or prune isolated git worktrees",
        "Session",
        args_hint="[list|new <name>|prune]",
        subcommands=("list", "new", "prune"),
        cli_only=True,
    ),
    CommandDef("compress", "Compress conversation history", "Session", aliases=("compact",), args_hint="[here [N]|--preview]"),
    CommandDef(
        "backup",
        "Create, list, or restore `~/.iris` config/state snapshots",
        "Session",
        args_hint="[create [label]|list|restore <id>]",
        subcommands=("create", "list", "restore"),
    ),
    CommandDef("plan", "Generate a markdown plan without executing", "Session", args_hint="<prompt>"),
    CommandDef("goal", "Set, view, or clear a standing session goal", "Session", args_hint="[text|show|clear]"),
    CommandDef("refine", "Review this session and extract lessons to knowledge/skills", "Session"),
    CommandDef("review", "Review recent workspace changes or discussed work", "Session", args_hint="[focus]"),
    CommandDef(
        "queue",
        "Queue a prompt for the next turn or manage queued prompts",
        "Session",
        aliases=("q",),
        args_hint="[<prompt>|list|rm <N>|clear]",
        subcommands=("list", "rm", "clear"),
    ),
    CommandDef("stop", "Clear pending work and interrupt active tasks", "Session"),
    CommandDef("pause", "Pause or resume new task execution", "Session", args_hint="[off]"),
    # Configuration
    CommandDef(
        "config",
        "Inspect or update `~/.iris/config.yaml`",
        "Configuration",
        args_hint="[show|get <key>|set <key> <val>|path|check]",
        subcommands=("show", "get", "set", "path", "check"),
    ),
    CommandDef("model", "View or switch the active model (supports <provider>:<model>)", "Configuration", args_hint="[id|provider:model|auto] [--global]"),
    CommandDef("models", "List qualifying OpenRouter models under current budget", "Configuration"),
    CommandDef(
        "providers",
        "List supported LLM providers, key status, or switch active provider",
        "Configuration",
        aliases=("provider",),
        args_hint="[list|set <provider> [model]] [--global]",
        subcommands=("list", "set"),
    ),
    CommandDef("personality", "Set or clear the assistant personality", "Configuration", args_hint="[name|off]"),
    CommandDef("reasoning", "Set reasoning level preference", "Configuration", args_hint="[auto|off|low|medium|high]"),
    CommandDef("skin", "Show or switch the terminal UI color theme", "Configuration", args_hint="[iris|midnight|matrix|amber|mono]"),
    CommandDef("statusbar", "Toggle the live status bar", "Configuration"),
    CommandDef("timestamps", "Toggle [HH:MM] message timestamps", "Configuration"),
    CommandDef("verbose", "Cycle tool progress verbosity", "Configuration"),
    CommandDef("yolo", "Toggle YOLO approval mode (skip dangerous-command prompts)", "Configuration"),
    CommandDef("approvals", "Show or set command approval mode", "Configuration", args_hint="[auto-safe|smart|manual|strict-ci|strict|normal|yolo]"),
    CommandDef("attach", "Attach an image, PDF, or text file to the session", "Tools & Skills", args_hint="<path>|list|clear"),
    CommandDef("voice", "Check voice status or speak text aloud", "Tools & Skills", args_hint="[status|speak <text>]"),
    # Tools, Skills & Knowledge
    CommandDef(
        "tools",
        "List, enable, or disable registered tools",
        "Tools & Skills",
        args_hint="[list|enable <name>|disable <name>]",
        subcommands=("list", "enable", "disable"),
    ),
    CommandDef("toolsets", "List available tool capability groups", "Tools & Skills"),
    CommandDef(
        "skills",
        "List, inspect, search, or import SKILL.md playbooks",
        "Tools & Skills",
        args_hint="[list|show <name>|search <q>|import-hermes]",
        subcommands=("list", "show", "search", "import-hermes"),
    ),
    CommandDef(
        "mcp",
        "List, add, remove, test, or import MCP servers",
        "Tools & Skills",
        args_hint="[list|add <name> <cmd-or-url>|remove <name>|test <name>|import [path]]",
        subcommands=("list", "add", "remove", "test", "import"),
    ),
    CommandDef(
        "schedule",
        "Manage budget-capped natural-language cron jobs",
        "Tools & Skills",
        aliases=("cron",),
        args_hint="[list|add <name> \"<when>\" \"<prompt>\"|remove <name>|run <name>|history]",
        subcommands=("list", "add", "remove", "run", "history"),
    ),
    CommandDef("memory", "List stored Briefing Cards", "Tools & Skills", aliases=("knowledge",)),
    CommandDef("pitfalls", "List recorded environment/code pitfalls", "Tools & Skills"),
    CommandDef("learn", "Save a persistent global user preference or rule", "Tools & Skills", args_hint="<rule>"),
    CommandDef("forget", "Remove matching global user preference lines", "Tools & Skills", args_hint="<keyword>"),
    CommandDef("init", "Generate or update AGENTS.md from a workspace scan", "Tools & Skills"),
    CommandDef(
        "reload",
        "Reload .env, config.yaml, or skills list",
        "Tools & Skills",
        args_hint="[env|config|skills]",
        subcommands=("env", "config", "skills"),
    ),
    # Info & Exit
    CommandDef("help", "Show available slash commands", "Info", aliases=("commands",), args_hint="[filter]"),
    CommandDef("palette", "Filter and preview slash commands", "Info", args_hint="[query]"),
    CommandDef("status", "Show session, model, token, and config summary", "Info"),
    CommandDef("context", "Show mounted tool groups, cached observations, and folding savings", "Info"),
    CommandDef("usage", "Show token usage and budget ledger", "Info"),
    CommandDef("budget", "Show spend circuit breakers and usage caps", "Info"),
    CommandDef("preflight", "Run firewall, API key, and live catalog checks", "Info"),
    CommandDef("diff", "Show git changes in the current workspace", "Info"),
    CommandDef("copy", "Copy the last assistant response to clipboard", "Info", cli_only=True),
    CommandDef("platforms", "Show messaging gateway platform configuration status", "Info"),
    CommandDef("version", "Show Iris Agent version", "Info", aliases=("v",)),
    CommandDef("debug", "Show sanitized diagnostic summary", "Info"),
    CommandDef("quit", "Exit the CLI", "Exit", aliases=("exit",)),
)


def build_command_lookup() -> dict[str, CommandDef]:
    """Map canonical names and aliases (without leading slash) to CommandDef."""
    lookup: dict[str, CommandDef] = {}
    for cmd in COMMAND_REGISTRY:
        lookup[cmd.name] = cmd
        for alias in cmd.aliases:
            lookup[alias] = cmd
    return lookup


COMMAND_LOOKUP: dict[str, CommandDef] = build_command_lookup()


def format_help(filter_text: str = "") -> str:
    """Format categorized slash command help text."""
    q = (filter_text or "").strip().lower()
    by_cat: dict[str, list[CommandDef]] = {}
    for cmd in COMMAND_REGISTRY:
        if q:
            hay = f"{cmd.name} {' '.join(cmd.aliases)} {cmd.description} {cmd.category}".lower()
            if q not in hay:
                continue
        by_cat.setdefault(cmd.category, []).append(cmd)
    if not by_cat:
        return f"No commands match '{filter_text}'."
    lines: list[str] = []
    for cat, cmds in by_cat.items():
        lines.append(f"[{cat}]")
        for c in cmds:
            alias_s = f" ({', '.join('/' + a for a in c.aliases)})" if c.aliases else ""
            args_s = f" {c.args_hint}" if c.args_hint else ""
            lines.append(f"  /{c.name}{args_s}{alias_s} — {c.description}")
    return "\n".join(lines)


def filter_commands(query: str = "", limit: int = 15) -> list[CommandDef]:
    """Fuzzy/substring filter over COMMAND_REGISTRY for the command palette."""
    q = (query or "").strip().lower().lstrip("/")
    if not q:
        return list(COMMAND_REGISTRY[:limit])
    scored: list[tuple[int, CommandDef]] = []
    for cmd in COMMAND_REGISTRY:
        if cmd.name.startswith(q):
            scored.append((0, cmd))
        elif any(a.startswith(q) for a in cmd.aliases):
            scored.append((1, cmd))
        elif q in cmd.name or q in cmd.description.lower() or q in cmd.category.lower():
            scored.append((2, cmd))
    scored.sort(key=lambda pair: (pair[0], pair[1].name))
    return [c for _, c in scored[:limit]]
