"""High-contrast Interactive Terminal UI (`IrisTUI`).

Features:
- 5 rich multi-tone color themes (`iris`, `midnight`, `matrix`, `amber`, `mono`)
- Turn dividers, distinct `❯ You` and `◆ Iris` role badges, left accent gutter on replies
- Colored `├─` tool execution tree with green `✓ OK` / coral `✗ FAIL` badges
- Rich markdown renderer (headings, bold, inline code, file:line citations, bullets, framed code blocks)
- Colorized slash-command output & segmented status bar
- Fuzzy command palette (`/palette` / `Ctrl+P`)
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from harness import __version__
from harness.cli.app import HarnessApp
from harness.cli.commands import filter_commands

try:
    import colorama

    colorama.just_fix_windows_console()
    _HAS_COLORAMA = True
except ImportError:
    _HAS_COLORAMA = False

try:
    from pygments import highlight as _pyg_highlight
    from pygments.formatters import TerminalFormatter
    from pygments.lexers import TextLexer, get_lexer_by_name
    from pygments.util import ClassNotFound

    _HAS_PYGMENTS = True
except ImportError:
    _HAS_PYGMENTS = False


@dataclass(frozen=True)
class Theme:
    """Multi-tone ANSI color palette for IrisTUI."""

    name: str
    accent: str
    secondary: str
    user_badge: str
    assistant_badge: str
    bold_text: str
    code_inline: str
    citation: str
    ok: str
    err: str
    warn: str
    muted: str
    prompt: str
    border: str
    reset: str = "\033[0m"


THEMES: dict[str, Theme] = {
    "iris": Theme(
        name="iris",
        accent="\033[96m",
        secondary="\033[95m",
        user_badge="\033[1;94m",
        assistant_badge="\033[1;96m",
        bold_text="\033[1;97m",
        code_inline="\033[93m",
        citation="\033[96m",
        ok="\033[92m",
        err="\033[91m",
        warn="\033[93m",
        muted="\033[90m",
        prompt="\033[1;94m",
        border="\033[36m",
    ),
    "midnight": Theme(
        name="midnight",
        accent="\033[95m",
        secondary="\033[94m",
        user_badge="\033[1;96m",
        assistant_badge="\033[1;95m",
        bold_text="\033[1;97m",
        code_inline="\033[93m",
        citation="\033[94m",
        ok="\033[92m",
        err="\033[91m",
        warn="\033[93m",
        muted="\033[90m",
        prompt="\033[1;95m",
        border="\033[35m",
    ),
    "matrix": Theme(
        name="matrix",
        accent="\033[92m",
        secondary="\033[32m",
        user_badge="\033[1;97m",
        assistant_badge="\033[1;92m",
        bold_text="\033[1;92m",
        code_inline="\033[93m",
        citation="\033[96m",
        ok="\033[92m",
        err="\033[91m",
        warn="\033[93m",
        muted="\033[90m",
        prompt="\033[1;92m",
        border="\033[32m",
    ),
    "amber": Theme(
        name="amber",
        accent="\033[93m",
        secondary="\033[95m",
        user_badge="\033[1;97m",
        assistant_badge="\033[1;93m",
        bold_text="\033[1;97m",
        code_inline="\033[96m",
        citation="\033[93m",
        ok="\033[92m",
        err="\033[91m",
        warn="\033[93m",
        muted="\033[90m",
        prompt="\033[1;93m",
        border="\033[33m",
    ),
    "mono": Theme(
        name="mono",
        accent="",
        secondary="",
        user_badge="",
        assistant_badge="",
        bold_text="",
        code_inline="",
        citation="",
        ok="",
        err="",
        warn="",
        muted="",
        prompt="",
        border="",
        reset="",
    ),
}

_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n(.*?)```", re.DOTALL)
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_CITATION_RE = re.compile(r"\b([A-Za-z0-9_.-]+\.(?:py|js|ts|md|json|yaml|toml|sh|ps1):[0-9]+(?:-[0-9]+)?)\b")
_TOOL_EVT_RE = re.compile(r"^\s*->\s*([A-Za-z0-9_]+)\((.*?)\)\s*\[(OK|FAIL)\s*([^\]]*)\]\s*$")


def get_theme(name: str | None) -> Theme:
    return THEMES.get((name or "iris").lower(), THEMES["iris"])


def highlight_code(code: str, lang: str = "", *, use_color: bool = True) -> str:
    """Highlight a fenced code block using Pygments when available."""
    if not use_color or not _HAS_PYGMENTS:
        return code
    try:
        lexer = get_lexer_by_name(lang.strip()) if lang.strip() else TextLexer()
    except ClassNotFound:
        lexer = TextLexer()
    return _pyg_highlight(code, lexer, TerminalFormatter()).rstrip("\n")


def _style_inline(line: str, th: Theme) -> str:
    if not th.accent:
        return line
    # Protect inline code spans first
    spans: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        spans.append(f"{th.code_inline}{m.group(1)}{th.reset}")
        return f"\x00C{len(spans) - 1}\x00"

    s = _INLINE_CODE_RE.sub(_stash_code, line)
    s = _BOLD_RE.sub(rf"{th.bold_text}\1{th.reset}", s)
    s = _CITATION_RE.sub(rf"{th.citation}\1{th.reset}", s)
    for idx, val in enumerate(spans):
        s = s.replace(f"\x00C{idx}\x00", val)
    return s


def render_markdown(text: str, *, theme: Theme | None = None, left_gutter: bool = False) -> str:
    """Render markdown with ANSI colors, framed code blocks, bullets, and optional gutter."""
    th = theme or THEMES["iris"]
    use_color = bool(th.accent)

    code_blocks: list[str] = []

    def _stash_block(match: re.Match[str]) -> str:
        lang = (match.group(1) or "code").strip()
        body = match.group(2).rstrip("\n")
        hi = highlight_code(body, lang, use_color=use_color)
        width = max(42, min(72, len(lang) + 12))
        if not use_color:
            framed = f"╭─ {lang} {'─' * max(2, width - len(lang) - 4)}╮\n{hi}\n╰{'─' * width}╯"
        else:
            top = f"{th.border}╭─ {th.secondary}{lang}{th.border} {'─' * max(2, width - len(lang) - 4)}╮{th.reset}"
            bot = f"{th.border}╰{'─' * width}╯{th.reset}"
            body_lines = [f"{th.border}│{th.reset} {ln}" for ln in hi.splitlines()]
            framed = "\n".join([top, *body_lines, bot])
        code_blocks.append(framed)
        return f"\x00B{len(code_blocks) - 1}\x00"

    processed = _FENCE_RE.sub(_stash_block, text or "")
    out_lines: list[str] = []
    for raw_ln in processed.splitlines():
        if raw_ln.startswith("\x00B") and raw_ln.endswith("\x00"):
            idx = int(raw_ln[2:-1])
            for blk_ln in code_blocks[idx].splitlines():
                out_lines.append(blk_ln)
            continue
        stripped = raw_ln.strip()
        if re.match(r"^#{1,3}\s+", stripped):
            ln = f"{th.accent}{th.bold_text}{stripped}{th.reset}" if use_color else stripped
        elif re.match(r"^[-*]\s+", raw_ln.lstrip()):
            indent = raw_ln[: len(raw_ln) - len(raw_ln.lstrip())]
            body = raw_ln.lstrip()[2:]
            bullet = f"{th.accent}•{th.reset}" if use_color else "•"
            ln = f"{indent}  {bullet} {_style_inline(body, th)}"
        elif re.match(r"^\d+\.\s+", raw_ln.lstrip()):
            m = re.match(r"^(\s*)(\d+\.)\s+(.*)$", raw_ln)
            if m:
                num = f"{th.secondary}{m.group(2)}{th.reset}" if use_color else m.group(2)
                ln = f"{m.group(1)}{num} {_style_inline(m.group(3), th)}"
            else:
                ln = _style_inline(raw_ln, th)
        elif stripped.endswith(":") and len(stripped) <= 28 and not stripped.startswith(("http", "C:")):
            ln = f"{th.bold_text}{th.accent}{raw_ln}{th.reset}" if use_color else raw_ln
        else:
            ln = _style_inline(raw_ln, th)
        out_lines.append(ln)

    if left_gutter and use_color:
        gutter = f"{th.border}▎{th.reset} "
        return "\n".join(gutter + ln for ln in out_lines)
    if left_gutter:
        return "\n".join("│ " + ln for ln in out_lines)
    return "\n".join(out_lines)


def format_command_output(text: str, *, theme: Theme | None = None) -> str:
    """Colorize structured slash-command output (headers, statuses, keys, spend)."""
    th = theme or THEMES["iris"]
    if not th.accent:
        return text
    out: list[str] = []
    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            out.append(f"{th.bold_text}{th.accent}{line}{th.reset}")
            continue
        colored = line
        # Status keywords
        colored = re.sub(r"\b(PASS|OK|ready|enabled|True)\b", rf"{th.ok}\1{th.reset}", colored)
        colored = re.sub(r"\b(FAIL|FAILED|MISSING|Blocked|Unauthorized|disabled|False)\b", rf"{th.err}\1{th.reset}", colored)
        colored = re.sub(r"\b(unset)\b", rf"{th.muted}\1{th.reset}", colored)
        colored = re.sub(r"\b(exit=0)\b", rf"{th.ok}\1{th.reset}", colored)
        colored = re.sub(r"(\$[0-9]+\.[0-9]+)", rf"{th.code_inline}\1{th.reset}", colored)
        colored = re.sub(r"(^|\s)(/[a-z][a-z0-9_-]*)", rf"\1{th.secondary}\2{th.reset}", colored)
        colored = re.sub(r"^(\s*-\s+)([a-z0-9_.-]+)(\s+\[)", rf"\1{th.bold_text}\2{th.reset}\3", colored)
        out.append(colored)
    return "\n".join(out)


class IrisTUI:
    """High-contrast interactive terminal wrapper around HarnessApp."""

    def __init__(self, app: HarnessApp) -> None:
        self.app = app
        self.history: list[str] = []
        self.turn_counter: int = 0

    @property
    def theme(self) -> Theme:
        return get_theme(str(self.app.config_manager.get("display.skin", "iris")))

    def _active_label(self) -> str:
        prov = self.app.config.active_provider or "openrouter"
        model = self.app.config.preferred_model_id or "auto"
        return f"{prov}:{model}"

    def format_banner(self) -> str:
        th = self.theme
        label = self._active_label()
        key_state = "ok" if self.app.api_key or self.app.config.active_provider != "openrouter" else "missing"
        l1_raw = f" ◆ Iris Agent v{__version__}  ·  {label}  ·  auth: {key_state} "
        l2_raw = " /help commands · /providers 28 APIs · /palette search · !cmd shell "
        width = max(68, len(l1_raw), len(l2_raw))
        top = f"╭{'─' * width}╮"
        bot = f"╰{'─' * width}╯"
        l1 = l1_raw.ljust(width)
        l2 = l2_raw.ljust(width)
        return (
            f"{th.border}{top}\n"
            f"│{th.reset}{th.bold_text}{l1}{th.reset}{th.border}│\n"
            f"│{th.reset}{th.muted}{l2}{th.reset}{th.border}│\n"
            f"{bot}{th.reset}"
        )

    def format_status_bar(self) -> str:
        th = self.theme
        label = self._active_label()
        sid = self.app.session_id[:12]
        toks = self.app.telemetry.total_tokens
        folded = self.app.engine.folder.total_tokens_saved_est
        cost = self.app.telemetry.total_cost_usd
        sbx = f"{th.ok}on{th.reset}" if self.app.config.sandbox_mode else f"{th.warn}off{th.reset}"
        sep = f" {th.muted}│{th.reset} "
        rule = f"{th.muted}{'─' * 76}{th.reset}"
        bar = (
            f"{th.accent}◆ {label}{th.reset}"
            f"{sep}{th.muted}● {sid}{th.reset}"
            f"{sep}{th.muted}tok {toks:,} (folded {folded:,}){th.reset}"
            f"{sep}{th.code_inline}${cost:.5f}{th.reset}"
            f"{sep}{th.muted}sbx:{th.reset}{sbx}"
        )
        return f"{rule}\n{bar}"

    def format_turn_divider(self, turn_num: int) -> str:
        th = self.theme
        stamp = dt.datetime.now().strftime("%H:%M")
        title = f" Turn {turn_num} · {stamp} "
        dash_len = max(8, 72 - len(title))
        return f"\n{th.muted}───{th.secondary}{title}{th.muted}{'─' * dash_len}{th.reset}"

    def format_user_message(self, text: str) -> str:
        th = self.theme
        return f"{th.user_badge}❯ You ›{th.reset} {th.bold_text}{text}{th.reset}"

    def format_assistant_header(self) -> str:
        th = self.theme
        return f"\n{th.assistant_badge}◆ Iris{th.reset} {th.muted}· {self._active_label()}{th.reset}"

    def format_tool_event(self, evt: str) -> str:
        th = self.theme
        m = _TOOL_EVT_RE.match(evt or "")
        if not m:
            return f"  {th.muted}├─{th.reset} {th.secondary}{evt.strip()}{th.reset}"
        name, arg, status, dur = m.group(1), m.group(2), m.group(3), m.group(4).strip()
        badge = f"{th.ok}[✓ OK {dur}]{th.reset}" if status == "OK" else f"{th.err}[✗ FAIL {dur}]{th.reset}"
        return (
            f"  {th.muted}├─{th.reset} {th.secondary}{name}{th.reset}"
            f"{th.muted}({th.reset}{th.code_inline}{arg}{th.reset}{th.muted}){th.reset} {badge}"
        )

    def format_turn_footer(self, path: str, retrieval_ms: float, steps: int) -> str:
        th = self.theme
        cost = self.app.telemetry.total_cost_usd
        return (
            f"  {th.muted}╰─ {th.accent}{path}{th.muted} · retrieval {retrieval_ms:.1f}ms"
            f" · {steps} step(s) · total {th.code_inline}${cost:.5f}{th.reset}"
        )

    def format_palette(self, query: str = "") -> str:
        th = self.theme
        items = filter_commands(query, limit=14)
        header = f"{th.bold_text}{th.accent}Command Palette{th.reset}" + (f" {th.muted}({query}){th.reset}" if query else "")
        lines = [header, f"{th.muted}{'─' * 64}{th.reset}"]
        for i, c in enumerate(items, 1):
            lines.append(f"  {th.muted}{i:>2}.{th.reset} {th.secondary}/{c.name:<12}{th.reset} {c.description}")
        return "\n".join(lines)

    def _timestamp_prefix(self) -> str:
        if not self.app.config_manager.get("display.timestamps", False):
            return ""
        now = dt.datetime.now().strftime("%H:%M")
        return f"{self.theme.muted}[{now}]{self.theme.reset} "

    async def run(self) -> None:
        print(self.format_banner())
        while not self.app.should_exit:
            if self.app.config_manager.get("display.statusbar", True):
                print(self.format_status_bar())
            th = self.theme
            prompt = f"{self._timestamp_prefix()}{th.user_badge}❯ You ›{th.reset} "
            if self.app.prompt_queue and not self.app.paused:
                raw = self.app.prompt_queue.pop(0).strip()
                print(f"{prompt}{raw} {th.muted}[queued]{th.reset}")
            else:
                try:
                    raw = input(prompt).strip()
                except (EOFError, KeyboardInterrupt):
                    print(f"\n{th.muted}Bye.{th.reset}")
                    break
            if not raw:
                continue
            self.history.append(raw)
            if raw == "\x10":  # Ctrl+P
                print(self.format_palette())
                continue
            if raw.lower() in ("exit", "quit"):
                print(f"{th.muted}Bye.{th.reset}")
                break
            try:
                if raw.startswith("/palette"):
                    q = raw[len("/palette") :].strip()
                    print(self.format_palette(q))
                    continue
                if raw.startswith("/") or raw.startswith("!"):
                    out = await self.app.handle_command(raw)
                    print(format_command_output(out, theme=th))
                    continue
                if self.app.paused:
                    print(f"{th.warn}Execution is paused. Use '/pause off' to resume.{th.reset}")
                    continue

                self.turn_counter += 1
                print(self.format_turn_divider(self.turn_counter))
                streamed_any = False

                def _on_tok(chunk: str) -> None:
                    nonlocal streamed_any
                    if not streamed_any:
                        print(self.format_assistant_header())
                    streamed_any = True
                    print(chunk, end="", flush=True)

                def _on_tool(evt: str) -> None:
                    verb = str(self.app.config_manager.get("display.verbose", "normal"))
                    if verb != "quiet":
                        print(self.format_tool_event(evt), flush=True)

                res = await self.app.run_user_turn(
                    raw,
                    on_token=_on_tok,
                    on_tool_event=_on_tool,
                )
                if streamed_any:
                    print()
                else:
                    print(self.format_assistant_header())
                    print(render_markdown(res.answer, theme=th, left_gutter=True))
                print(self.format_turn_footer(res.path.value, res.retrieval_ms, len(res.receipts)))
                if self.app.router.last_notice:
                    print(f"  {th.warn}[Notice] {self.app.router.last_notice}{th.reset}")
            except Exception as exc:  # noqa: BLE001
                print(f"  {th.err}[Error] {exc}{th.reset}")
