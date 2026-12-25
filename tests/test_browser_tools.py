"""Unit tests for Phase 1.2: Lazy Compact-ARIA Browser Automation & WebFirewall localhost toggle."""

from __future__ import annotations

import asyncio
from pathlib import Path

from harness.context.cache import ObservationCache
from harness.tools.browser_tools import BrowserPageState, extract_compact_aria_snapshot, register_browser_tools
from harness.tools.registry import ToolRegistry
from harness.tools.web_firewall import WebFirewall, WebFirewallError


class _MockBrowserBackend:
    def __init__(self, html: str, final_url: str = "https://example.com/app") -> None:
        self.html = html
        self.final_url = final_url
        self.actions: list[tuple[str, str, str]] = []

    async def open(self, url: str, *, wait_for: str = "domcontentloaded") -> BrowserPageState:
        return BrowserPageState(url=self.final_url, title="Demo App", html=self.html)

    async def snapshot(self) -> BrowserPageState:
        return BrowserPageState(url=self.final_url, title="Demo App", html=self.html)

    async def act(self, action: str, ref: str = "", text: str = "") -> str:
        self.actions.append((action, ref, text))
        return f"Executed {action} on {ref}"

    async def screenshot(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\x89PNG\r\n\x1a\n")
        return out_path

    async def close(self) -> None:
        pass


def test_browser_group_is_zero_tokens_when_unmounted(tmp_path: Path) -> None:
    reg = ToolRegistry()
    register_browser_tools(reg, tmp_path, backend=_MockBrowserBackend("<h1>Hi</h1>"))
    names_at_rest = {s["function"]["name"] for s in reg.get_schemas()}
    assert not (names_at_rest & {"browser_open", "browser_snapshot", "browser_act", "browser_screenshot"})
    reg.mount_group("browser")
    names_mounted = {s["function"]["name"] for s in reg.get_schemas()}
    assert {"browser_open", "browser_snapshot", "browser_act", "browser_screenshot"}.issubset(names_mounted)


def test_compact_aria_snapshot_extracts_refs_and_strips_scripts() -> None:
    html = (
        "<html><head><title>Login</title><script>alert(1)</script></head>"
        "<body><h1>Welcome</h1>"
        "<input type='email' placeholder='Email address'>"
        "<button>Sign in</button>"
        "<a href='/help'>Need help?</a></body></html>"
    )
    snap, elems = extract_compact_aria_snapshot(html, "https://example.com/login")
    assert "[e1]" in snap and "Email address" in snap
    assert "[e2]" in snap and "Sign in" in snap
    assert "[e3]" in snap and "Need help?" in snap
    assert "alert(1)" not in snap
    assert len(elems) == 3


def test_webfirewall_localhost_dev_toggle() -> None:
    strict = WebFirewall(resolve_dns=False)
    try:
        strict.validate_url("http://localhost:3000/test")
        raise AssertionError("Expected SSRF block")
    except WebFirewallError as exc:
        assert "SSRF" in exc.category

    dev = WebFirewall(resolve_dns=False, allow_localhost_dev=True)
    assert dev.validate_url("http://localhost:3000/test") == "http://localhost:3000/test"
    assert dev.validate_url("http://127.0.0.1:8080/health") == "http://127.0.0.1:8080/health"
    # Still blocks metadata SSRF even with allow_localhost_dev=True!
    try:
        dev.validate_url("http://169.254.169.254/latest/meta-data/")
        raise AssertionError("Expected metadata IP block")
    except WebFirewallError:
        pass


def test_browser_session_firewall_captcha_and_screenshot_jail(tmp_path: Path) -> None:
    cache = ObservationCache()
    fw = WebFirewall(resolve_dns=False)
    good = _MockBrowserBackend("<button>Continue</button>", final_url="https://example.com/ok")
    session = register_browser_tools(ToolRegistry(), tmp_path, obs_cache=cache, firewall=fw, backend=good)

    async def _run() -> None:
        blocked = await session.open("http://127.0.0.1:8000/secret")
        assert "[WEB-FIREWALL" in blocked

        ok = await session.open("https://example.com/ok")
        assert "[e1]" in ok and "Continue" in ok
        assert cache.list_ids()

        shot_bad = await session.screenshot("../escape.png")
        assert "escapes workspace jail" in shot_bad
        shot_ok = await session.screenshot("shots/home.png")
        assert "Saved screenshot" in shot_ok
        assert (tmp_path / "shots" / "home.png").is_file()

        # CAPTCHA wall aborts cleanly without bypass
        session.backend = _MockBrowserBackend("<div>Please verify you are human (cf-turnstile)</div>", final_url="https://example.com/gate")
        cap = await session.open("https://example.com/gate")
        assert "[WEB-FIREWALL CAPTCHA]" in cap

    asyncio.run(_run())
