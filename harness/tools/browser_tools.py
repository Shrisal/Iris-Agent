"""Lazy Compact-ARIA Browser Automation tools (`group="browser"`, 0 Turn-1 schema tokens when unused)."""

from __future__ import annotations

import html
import re
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol

from harness.context.cache import ObservationCache
from harness.tools.registry import ToolRegistry, ToolSpec
from harness.tools.web_firewall import WebFirewall, WebFirewallError

_INTERACTIVE_TAGS = {"a", "button", "input", "select", "textarea", "option", "summary"}
_INTERACTIVE_ROLES = {
    "button",
    "link",
    "textbox",
    "searchbox",
    "combobox",
    "listbox",
    "checkbox",
    "radio",
    "menuitem",
    "tab",
    "switch",
}


class BrowserUnavailableError(RuntimeError):
    """Raised when optional Playwright browser dependencies are not installed."""


@dataclass
class AriaElement:
    """Compact numbered interactive element reference (`[e1]`, `[e2]`, ...)."""

    ref: str
    role: str
    label: str
    href: str = ""
    input_type: str = ""


@dataclass
class BrowserPageState:
    """Current browser page state returned by a BrowserBackend."""

    url: str
    title: str
    html: str
    elements: list[AriaElement] = field(default_factory=list)


class BrowserBackend(Protocol):
    """Protocol implemented by PlaywrightBrowserBackend and unit-test mocks."""

    async def open(self, url: str, *, wait_for: str = "domcontentloaded") -> BrowserPageState: ...
    async def snapshot(self) -> BrowserPageState: ...
    async def act(self, action: str, ref: str = "", text: str = "") -> str: ...
    async def screenshot(self, out_path: Path) -> Path: ...
    async def close(self) -> None: ...


class _InteractiveHTMLParser(HTMLParser):
    """Lightweight stdlib parser that extracts compact `[eN]` interactive elements from HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: list[AriaElement] = []
        self._current_tag: str | None = None
        self._current_attrs: dict[str, str] = {}
        self._current_text: list[str] = []
        self._skip_depth = 0
        self._title_active = False
        self.title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t in ("script", "style", "noscript"):
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t == "title":
            self._title_active = True
            return
        role = attr_map.get("role", "").lower()
        is_interactive = t in _INTERACTIVE_TAGS or role in _INTERACTIVE_ROLES
        if is_interactive:
            self._current_tag = t
            self._current_attrs = attr_map
            self._current_text = []
            if t == "input":
                self._flush_current()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._title_active:
            self.title_parts.append(data)
        if self._current_tag is not None:
            self._current_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript") and self._skip_depth:
            self._skip_depth -= 1
            return
        if t == "title":
            self._title_active = False
            return
        if self._current_tag == t:
            self._flush_current()

    def _flush_current(self) -> None:
        if self._current_tag is None:
            return
        t = self._current_tag
        attrs = self._current_attrs
        label = (
            attrs.get("aria-label")
            or " ".join(self._current_text).strip()
            or attrs.get("placeholder")
            or attrs.get("value")
            or attrs.get("name")
            or ""
        )
        label = re.sub(r"\s+", " ", html.unescape(label)).strip()[:80]
        role = attrs.get("role", "").lower() or (
            "link" if t == "a" else "textbox" if t in ("input", "textarea") else t
        )
        idx = len(self.elements) + 1
        self.elements.append(
            AriaElement(
                ref=f"e{idx}",
                role=role,
                label=label,
                href=attrs.get("href", "")[:120],
                input_type=attrs.get("type", ""),
            )
        )
        self._current_tag = None
        self._current_attrs = {}
        self._current_text = []


def extract_compact_aria_snapshot(
    raw_html: str,
    url: str,
    title: str = "",
    *,
    elements: list[AriaElement] | None = None,
    mode: str = "interactive",
    max_tokens: int = 1500,
) -> tuple[str, list[AriaElement]]:
    """Build a compact, prompt-injection-sanitized ARIA element list + text digest."""
    parser = _InteractiveHTMLParser()
    parser.feed(raw_html or "")
    parsed_title = title or " ".join(parser.title_parts).strip()
    elems = elements if elements else parser.elements

    lines: list[str] = [f"[Browser Snapshot] {parsed_title or '(untitled)'} — {url}"]
    if elems:
        lines.append("Interactive elements:")
        for el in elems[:60]:
            extra = f" ({el.input_type})" if el.input_type else ""
            lbl = f' "{el.label}"' if el.label else ""
            lines.append(f"  [{el.ref}] {el.role}{extra}{lbl}")

    max_chars = max(400, int(max_tokens) * 4)
    if mode != "interactive_only":
        header_len = sum(len(ln) + 1 for ln in lines)
        remaining = max(200, max_chars - header_len - 80)
        digest = WebFirewall.sanitize_html_to_text(raw_html or "", source_url=url, max_chars=remaining)
        if digest:
            lines.append("")
            lines.append(digest)

    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 20] + "\n... [truncated]"
    return text, elems


class PlaywrightBrowserBackend:
    """Lazy Playwright Chromium backend (only imported when a browser tool executes)."""

    def __init__(self, *, headless: bool = True, timeout_ms: int = 20_000) -> None:
        self.headless = headless
        self.timeout_ms = timeout_ms
        self._pw: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._ref_selectors: dict[str, str] = {}

    async def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        try:
            from playwright.async_api import async_playwright  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BrowserUnavailableError(
                'Playwright is not installed. Run: pip install "iris-agent[browser]" && playwright install chromium'
            ) from exc
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=self.headless)
        self._page = await self._browser.new_page()
        self._page.set_default_timeout(self.timeout_ms)
        return self._page

    async def open(self, url: str, *, wait_for: str = "domcontentloaded") -> BrowserPageState:
        page = await self._ensure_page()
        wait_state = wait_for if wait_for in ("load", "domcontentloaded", "networkidle", "commit") else "domcontentloaded"
        await page.goto(url, wait_until=wait_state)
        return await self.snapshot()

    async def snapshot(self) -> BrowserPageState:
        page = await self._ensure_page()
        raw_html = await page.content()
        title = await page.title()
        url = page.url
        parser = _InteractiveHTMLParser()
        parser.feed(raw_html)
        self._ref_selectors.clear()
        for el in parser.elements[:60]:
            if el.label:
                safe_lbl = el.label.replace('"', '\\"')
                self._ref_selectors[el.ref] = f'role={el.role}[name="{safe_lbl}"]'
            elif el.href:
                self._ref_selectors[el.ref] = f'a[href="{el.href}"]'
        return BrowserPageState(url=url, title=title, html=raw_html, elements=parser.elements)

    async def act(self, action: str, ref: str = "", text: str = "") -> str:
        page = await self._ensure_page()
        act_low = (action or "").strip().lower()
        clean_ref = (ref or "").strip().strip("[]")
        if act_low == "scroll":
            delta = 600 if text.lower() != "up" else -600
            await page.mouse.wheel(0, delta)
            return f"Scrolled {'down' if delta > 0 else 'up'}."
        if act_low == "press":
            await page.keyboard.press(text or "Enter")
            return f"Pressed key '{text or 'Enter'}'."
        selector = self._ref_selectors.get(clean_ref)
        if not selector:
            return f"Error: unknown element ref '[{clean_ref}]'. Call browser_snapshot first."
        locator = page.locator(selector).first
        if act_low == "click":
            await locator.click()
            return f"Clicked [{clean_ref}]."
        if act_low == "fill":
            await locator.fill(text)
            return f"Filled [{clean_ref}] with {len(text)} char(s)."
        if act_low == "select":
            await locator.select_option(text)
            return f"Selected '{text}' in [{clean_ref}]."
        return f"Error: unsupported browser action '{action}' (use click|fill|select|press|scroll)."

    async def screenshot(self, out_path: Path) -> Path:
        page = await self._ensure_page()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(out_path))
        return out_path

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._pw is not None:
            await self._pw.stop()
            self._pw = None
        self._page = None


class BrowserSession:
    """Firewall-guarded browser session storing compact snapshots in ObservationCache."""

    def __init__(
        self,
        workspace_dir: Path,
        obs_cache: ObservationCache | None = None,
        *,
        firewall: WebFirewall | None = None,
        backend: BrowserBackend | None = None,
        allow_localhost_dev: bool = False,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.obs_cache = obs_cache
        self.firewall = firewall or WebFirewall(allow_localhost_dev=allow_localhost_dev)
        self.backend: BrowserBackend = backend or PlaywrightBrowserBackend()
        self.screenshots_dir = self.workspace_dir / ".harness_data" / "screenshots"
        self.last_url: str = ""
        self.last_elements: dict[str, AriaElement] = {}

    async def open(self, url: str, wait_for: str = "domcontentloaded") -> str:
        try:
            clean_url = self.firewall.validate_url(url)
        except WebFirewallError as exc:
            return str(exc)
        try:
            state = await self.backend.open(clean_url, wait_for=wait_for)
        except BrowserUnavailableError as exc:
            return f"Error: {exc}"
        # Checkpoint 2: validate final URL after any client/server redirects
        try:
            self.firewall.validate_url(state.url)
        except WebFirewallError as exc:
            return f"[WEB-FIREWALL REDIRECT] Blocked redirect target '{state.url}': {exc.reason}"
        # Checkpoint 3: abort cleanly on CAPTCHA / anti-bot gates (never bypass)
        if WebFirewall.is_captcha_page(state.html):
            return (
                f"[WEB-FIREWALL CAPTCHA] Blocked '{state.url}': anti-bot/CAPTCHA challenge detected. "
                "Stopping without attempting bypass."
            )
        self.last_url = state.url
        snap, elems = extract_compact_aria_snapshot(state.html, state.url, state.title, elements=state.elements)
        self.last_elements = {e.ref: e for e in elems}
        if self.obs_cache is not None:
            self.obs_cache.store(tool_name="browser_open", raw_content=snap)
        return snap

    async def snapshot(self, mode: str = "interactive", max_tokens: int = 1500) -> str:
        try:
            state = await self.backend.snapshot()
        except BrowserUnavailableError as exc:
            return f"Error: {exc}"
        if WebFirewall.is_captcha_page(state.html):
            return (
                f"[WEB-FIREWALL CAPTCHA] Blocked '{state.url}': anti-bot/CAPTCHA challenge detected. "
                "Stopping without attempting bypass."
            )
        self.last_url = state.url
        snap, elems = extract_compact_aria_snapshot(
            state.html,
            state.url,
            state.title,
            elements=state.elements,
            mode=mode,
            max_tokens=max_tokens,
        )
        self.last_elements = {e.ref: e for e in elems}
        if self.obs_cache is not None:
            self.obs_cache.store(tool_name="browser_snapshot", raw_content=snap)
        return snap

    async def act(self, action: str, ref: str = "", text: str = "") -> str:
        try:
            return await self.backend.act(action, ref=ref, text=text)
        except BrowserUnavailableError as exc:
            return f"Error: {exc}"

    async def screenshot(self, path: str = "") -> str:
        if path:
            candidate = (self.workspace_dir / path).resolve()
            try:
                candidate.relative_to(self.workspace_dir)
            except ValueError:
                return f"Error: screenshot path '{path}' escapes workspace jail."
            target = candidate
        else:
            target = self.screenshots_dir / f"page_{int(time.time() * 1000)}.png"
        try:
            saved = await self.backend.screenshot(target)
        except BrowserUnavailableError as exc:
            return f"Error: {exc}"
        return f"Saved screenshot to {saved}"


def register_browser_tools(
    registry: ToolRegistry,
    workspace_dir: Path,
    obs_cache: ObservationCache | None = None,
    *,
    firewall: WebFirewall | None = None,
    backend: BrowserBackend | None = None,
    allow_localhost_dev: bool = False,
) -> BrowserSession:
    """Register the 4 ultra-lean browser tools under lazy group ``browser``."""
    session = BrowserSession(
        workspace_dir,
        obs_cache=obs_cache,
        firewall=firewall,
        backend=backend,
        allow_localhost_dev=allow_localhost_dev,
    )

    registry.register(
        ToolSpec(
            name="browser_open",
            description="Open a URL in the firewall-guarded headless browser and return a compact ARIA snapshot.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "http(s) URL to open."},
                    "wait_for": {"type": "string", "description": "domcontentloaded|load|networkidle."},
                },
                "required": ["url"],
            },
            handler=session.open,
            group="browser",
            read_only=True,
        )
    )
    registry.register(
        ToolSpec(
            name="browser_snapshot",
            description="Extract compact [eN] interactive ARIA elements and text digest from the current page.",
            parameters={
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "description": "interactive|interactive_only|full."},
                    "max_tokens": {"type": "integer", "description": "Token cap (default 1500)."},
                },
                "required": [],
            },
            handler=session.snapshot,
            group="browser",
            read_only=True,
        )
    )
    registry.register(
        ToolSpec(
            name="browser_act",
            description="Interact with an element reference [eN] (click, fill, select, press, scroll).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "click|fill|select|press|scroll."},
                    "ref": {"type": "string", "description": "Element reference like e1 or [e1]."},
                    "text": {"type": "string", "description": "Input text, option value, key name, or up/down."},
                },
                "required": ["action"],
            },
            handler=session.act,
            group="browser",
            read_only=False,
        )
    )
    registry.register(
        ToolSpec(
            name="browser_screenshot",
            description="Save a PNG screenshot of the current browser page inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Optional relative path inside the workspace."},
                },
                "required": [],
            },
            handler=session.screenshot,
            group="browser",
            read_only=False,
        )
    )
    return session
