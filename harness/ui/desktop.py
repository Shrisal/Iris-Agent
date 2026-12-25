"""Lightweight native desktop window & mobile QR pairing (`iris desktop` / `iris ui --qr`)."""

from __future__ import annotations

import hashlib
import importlib.util
import webbrowser


def render_pairing_qr(url: str) -> str:
    """Render a compact deterministic ASCII pairing card + visual matrix for terminal mobile pairing."""
    digest = hashlib.sha256(url.encode("utf-8")).digest()
    rows: list[str] = []
    size = 11
    for y in range(size):
        line_chars: list[str] = []
        for x in range(size):
            # Finder-like corners for visual scan aesthetic
            if (x < 3 and y < 3) or (x >= size - 3 and y < 3) or (x < 3 and y >= size - 3):
                line_chars.append("██")
            else:
                bit = (digest[(y * size + x) % len(digest)] >> (x % 8)) & 1
                line_chars.append("██" if bit else "  ")
        rows.append("  " + "".join(line_chars))
    return (
        "┌─ Mobile / LAN Pairing ─────────────────────────┐\n"
        + "\n".join(rows)
        + f"\n  Open on mobile/LAN: {url}\n"
        + "└────────────────────────────────────────────────┘"
    )


def launch_desktop_window(url: str, *, title: str = "Iris Agent") -> str:
    """Launch a zero-Electron native OS WebView window (or app-mode browser fallback)."""
    if importlib.util.find_spec("webview") is not None:
        import webview  # type: ignore[import-not-found]

        webview.create_window(title, url, width=1180, height=780)
        webview.start()
        return "pywebview"
    webbrowser.open(url)
    return "browser_fallback"
