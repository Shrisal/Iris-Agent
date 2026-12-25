"""Interactive Terminal UI (`IrisTUI`) with themes, markdown highlighting, status bar & fuzzy palette."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Any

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
    """ANSI color palette for IrisTUI."""

    name: str
    accent: str
    muted: str
    ok: str
    warn: str
    prompt: str
    border: str
    reset: str = "\033[0m"


THEMES: dict[str, Theme] = {
    "iris": Theme("iris", "\033[36m", "\033[90m", "\033[32m", "\033[33m", "\033[1;36m", "\033[34m"),
    "midnight": Theme("midnight", "\033[35m", "\033[90m", "\033[36m", "\033[33m", "\033[1;35m", "\033[35m"),
    "matrix": Theme("matrix", "\033[32m", "\033[90m", "\033[1;32m", "\033[33m", "\033[1;32m", "\033[32m"),
    "amber": Theme("amber", "\033[33m", "\033[90m", "\033[32m", "\033[1;33m", "\033[1;33m", "\033[33m"),
    "mono": Theme("mono", "", "", "", "", "", "", ""),
}

_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n(.*?)```", re.DOTALL)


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


def render_markdown(text: str, *, theme: Theme | None = None) -> str:
    """Render markdown with optional ANSI colors and highlighted fenced code blocks."""
    th = theme or THEMES["iris"]
    use_color = bool(th.accent)

    def _repl(match: re.Match[str]) -> str:
        lang = match.group(1) or ""
        body = match.group(2)
        hi = highlight_code(body, lang, use_color=use_color)
        if not use_color:
            return f"```{lang}\n{hi}\n```"
        return f"{th.muted}--- {lang or 'code'} ---{th.reset}\n{hi}\n{th.muted}---{th.reset}"

    out = _FENCE_RE.sub(_repl, text)
    if use_color:
        out = re.sub(r"^(#{1,3}\s+.+)$", rf"{th.accent}\1{th.reset}", out, flags=re.MULTILINE)
    return out


class IrisTUI:
    """Rich interactive terminal wrapper around HarnessApp."""

    def __init__(self, app: HarnessApp) -> None:
        self.app = app
        self.history: list[str] = []

    @property
    def theme(self) -> Theme:
        return get_theme(str(self.app.config_manager.get("display.skin", "iris")))

    def format_banner(self) -> str:
        th = self.theme
        model = self.app.config.preferred_model_id or "auto"
        key_state = "ok" if self.app.api_key else "missing"
        l1_raw = f" Iris Agent v{__version__}  ·  model: {model}  ·  key: {key_state} "
        l2_raw = " /help commands · /palette search · !cmd shell · /exit quit "
        width = max(64, len(l1_raw), len(l2_raw))
        top = f"╭{'─' * width}╮"
        bot = f"╰{'─' * width}╯"
        l1 = l1_raw.ljust(width)
        l2 = l2_raw.ljust(width)
        return f"{th.border}{top}\n│{th.reset}{l1}{th.border}│\n│{th.reset}{th.muted}{l2}{th.reset}{th.border}│\n{bot}{th.reset}"

    def format_status_bar(self) -> str:
        th = self.theme
        model = self.app.config.preferred_model_id or "auto"
        sid = self.app.session_id[:12]
        toks = self.app.telemetry.total_tokens
        folded = self.app.engine.folder.total_tokens_saved_est
        cost = self.app.telemetry.total_cost_usd
        sbx = "on" if self.app.config.sandbox_mode else "off"
        return (
            f"{th.muted}[{model} | session={sid} | tok={toks:,} | "
            f"folded={folded:,} | ${cost:.5f} | sandbox={sbx}]{th.reset}"
        )

    def format_palette(self, query: str = "") -> str:
        th = self.theme
        items = filter_commands(query, limit=12)
        lines = [f"{th.accent}Command Palette{th.reset}" + (f" ({query})" if query else "")]
        for i, c in enumerate(items, 1):
            lines.append(f"  {i:>2}. {th.accent}/{c.name:<12}{th.reset} {c.description}")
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
            prompt = f"{self._timestamp_prefix()}{th.prompt}iris>{th.reset} "
            if self.app.prompt_queue and not self.app.paused:
                raw = self.app.prompt_queue.pop(0).strip()
                print(f"{prompt}{raw} {th.muted}[queued]{th.reset}")
            else:
                try:
                    raw = input(prompt).strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nBye.")
                    break
            if not raw:
                continue
            self.history.append(raw)
            if raw == "\x10":  # Ctrl+P
                print(self.format_palette())
                continue
            if raw.lower() in ("exit", "quit"):
                print("Bye.")
                break
            try:
                if raw.startswith("/palette"):
                    q = raw[len("/palette") :].strip()
                    print(self.format_palette(q))
                    continue
                if raw.startswith("/") or raw.startswith("!"):
                    out = await self.app.handle_command(raw)
                    print(render_markdown(out, theme=th))
                    continue
                if self.app.paused:
                    print(f"{th.warn}Execution is paused. Use '/pause off' to resume.{th.reset}")
                    continue

                streamed_any = False

                def _on_tok(chunk: str) -> None:
                    nonlocal streamed_any
                    streamed_any = True
                    print(chunk, end="", flush=True)

                def _on_tool(evt: str) -> None:
                    verb = str(self.app.config_manager.get("display.verbose", "normal"))
                    if verb != "quiet":
                        print(f"{th.muted}{evt}{th.reset}", flush=True)

                res = await self.app.run_user_turn(
                    raw,
                    on_token=_on_tok,
                    on_tool_event=_on_tool,
                )
                if streamed_any:
                    print()
                else:
                    print(render_markdown(res.answer, theme=th))
                print(
                    f"{th.muted}[{res.path.value} | retrieval={res.retrieval_ms:.1f}ms | steps={len(res.receipts)}]{th.reset}"
                )
                if self.app.router.last_notice:
                    print(f"{th.warn}[Notice] {self.app.router.last_notice}{th.reset}")
            except Exception as exc:  # noqa: BLE001
                print(f"{th.warn}[Error] {exc}{th.reset}")
