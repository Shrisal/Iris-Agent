"""Zero-dependency responsive local Web/mobile dashboard server (`iris ui`)."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from harness import __version__
from harness.cli.app import HarnessApp

_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Iris Agent v{version}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#a371f7; --ok:#3fb950; --warn:#d29922; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); }}
  header {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; padding:12px 16px; border-bottom:1px solid var(--border); background:var(--card); }}
  header h1 {{ font-size:16px; margin:0; color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:1fr; gap:12px; padding:12px; max-width:1200px; margin:0 auto; }}
  @media(min-width:900px) {{ .grid {{ grid-template-columns:2fr 1fr; }} }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .card h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); margin:0 0 10px; }}
  #chat-log {{ height:360px; overflow-y:auto; display:flex; flex-direction:column; gap:8px; margin-bottom:10px; }}
  .msg {{ padding:8px 10px; border-radius:8px; white-space:pre-wrap; font-size:14px; line-height:1.4; }}
  .msg.user {{ background:#1f2937; align-self:flex-end; max-width:85%; }}
  .msg.iris {{ background:#1c2128; border-left:3px solid var(--accent); }}
  .row {{ display:flex; gap:8px; }}
  input, button {{ background:#0d1117; color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:8px 10px; font-size:14px; }}
  input {{ flex:1; }}
  button {{ cursor:pointer; background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }}
  button.sec {{ background:transparent; color:var(--fg); border-color:var(--border); }}
  .badge {{ font-size:12px; color:var(--muted); }}
  pre {{ background:#0d1117; padding:8px; border-radius:6px; overflow-x:auto; font-size:12px; margin:0; }}
</style>
</head>
<body>
<header>
  <h1>◆ Iris Agent v{version}</h1>
  <div class="row">
    <span id="meta" class="badge">loading...</span>
    <button class="sec" onclick="doUndo()">↩ Undo</button>
    <button class="sec" onclick="refreshAll()">⟳</button>
  </div>
</header>
<div class="grid">
  <section class="card">
    <h2>Live Chat &amp; Tool Timeline</h2>
    <div id="chat-log"></div>
    <form class="row" onsubmit="sendPrompt(event)">
      <input id="prompt-in" placeholder="Ask Iris anything..." autocomplete="off">
      <button type="submit">Send</button>
    </form>
  </section>
  <aside style="display:flex;flex-direction:column;gap:12px;">
    <section class="card">
      <h2>SpendLedger &amp; Model</h2>
      <pre id="budget-box">loading...</pre>
      <div class="row" style="margin-top:8px;">
        <input id="model-in" placeholder="provider:model">
        <button class="sec" onclick="switchModel()">Set</button>
      </div>
    </section>
    <section class="card">
      <h2>4-Layer Knowledge Studio</h2>
      <pre id="kb-box">loading...</pre>
    </section>
    <section class="card">
      <h2>MCP &amp; Cron Status</h2>
      <pre id="eco-box">loading...</pre>
    </section>
  </aside>
</div>
<script>
const tok = new URLSearchParams(location.search).get('token') || '';
const hdrs = () => tok ? {{'Content-Type':'application/json','Authorization':'Bearer '+tok}} : {{'Content-Type':'application/json'}};
const api = (p, opts={{}}) => fetch(p, Object.assign({{headers:hdrs()}}, opts)).then(r => r.json());
function addMsg(cls, txt) {{
  const d = document.createElement('div'); d.className = 'msg '+cls; d.textContent = txt;
  const log = document.getElementById('chat-log'); log.appendChild(d); log.scrollTop = log.scrollHeight;
}}
async function refreshAll() {{
  const st = await api('/api/status');
  document.getElementById('meta').textContent = `${{st.provider}}:${{st.model}} · $${{(st.cost_usd||0).toFixed(5)}}`;
  document.getElementById('budget-box').textContent = st.budget_report || '';
  document.getElementById('eco-box').textContent = `MCP servers: ${{(st.mcp_servers||[]).length}}\\nCron jobs: ${{(st.cron_jobs||[]).length}}`;
  const kb = await api('/api/knowledge');
  document.getElementById('kb-box').textContent = `Cards: ${{(kb.cards||[]).length}}\\nPitfalls: ${{(kb.pitfalls||[]).length}}\\nSkills: ${{(kb.skills||[]).length}}`;
}}
async function sendPrompt(e) {{
  e.preventDefault();
  const inp = document.getElementById('prompt-in'); const p = inp.value.trim(); if (!p) return;
  inp.value = ''; addMsg('user', p);
  const res = await api('/api/chat', {{method:'POST', body:JSON.stringify({{prompt:p}})}});
  addMsg('iris', res.answer || res.error || '(no response)');
  refreshAll();
}}
async function doUndo() {{
  const res = await api('/api/undo', {{method:'POST', body:'{{}}'}});
  addMsg('iris', 'Undo restored: ' + ((res.restored||[]).join(', ') || 'nothing to revert'));
}}
async function switchModel() {{
  const t = document.getElementById('model-in').value.trim(); if (!t) return;
  const res = await api('/api/model', {{method:'POST', body:JSON.stringify({{target:t}})}});
  addMsg('iris', res.message || 'Model updated'); refreshAll();
}}
refreshAll();
</script>
</body>
</html>
"""


def render_dashboard_html() -> str:
    """Return responsive mobile-friendly HTML dashboard for `iris ui`."""
    return _DASHBOARD_HTML.format(version=__version__)


class IrisWebUI:
    """Zero-dependency HTTP/1.1 local/LAN dashboard wrapping HarnessApp."""

    def __init__(
        self,
        app: HarnessApp,
        *,
        host: str = "127.0.0.1",
        port: int = 8788,
        auth_token: str = "",
    ) -> None:
        self.app = app
        self.host = host
        self.port = port
        self.auth_token = (auth_token or "").strip()

    def _is_authorized(self, headers: dict[str, str], query_params: dict[str, list[str]]) -> bool:
        if not self.auth_token:
            return True
        auth_hdr = headers.get("authorization", "")
        if auth_hdr.lower().startswith("bearer ") and auth_hdr[7:].strip() == self.auth_token:
            return True
        if query_params.get("token", [""])[0] == self.auth_token:
            return True
        return False

    async def handle_api(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> tuple[int, str, bytes]:
        """Handle a single HTTP request and return `(status_code, content_type, body)`."""
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        parsed = urlparse(raw_path)
        path = parsed.path or "/"
        qs = parse_qs(parsed.query)

        if path == "/" and method == "GET":
            if self.auth_token and not self._is_authorized(hdrs, qs):
                return 401, "application/json", json.dumps({"error": "Unauthorized (provide ?token= or Bearer token)"}).encode("utf-8")
            return 200, "text/html; charset=utf-8", render_dashboard_html().encode("utf-8")

        if path.startswith("/api/") and not self._is_authorized(hdrs, qs):
            return 401, "application/json", json.dumps({"error": "Unauthorized"}).encode("utf-8")

        try:
            body = json.loads(body_bytes.decode("utf-8")) if body_bytes.strip() else {}
        except json.JSONDecodeError:
            return 400, "application/json", json.dumps({"error": "Invalid JSON"}).encode("utf-8")

        if path == "/api/status" and method == "GET":
            mcp_servers = [s.name for s in self.app.mcp_manager.list_servers()] if hasattr(self.app, "mcp_manager") else []
            cron_jobs: list[str] = []
            cron_db = self.app.config_manager.home / "cron.db"
            if cron_db.is_file():
                from harness.cron.store import CronStore

                st = CronStore(cron_db)
                try:
                    cron_jobs = [j.name for j in st.list_jobs()]
                finally:
                    st.close()
            payload = {
                "version": __version__,
                "provider": self.app.config.active_provider,
                "model": self.app.config.preferred_model_id or "auto",
                "session_id": self.app.session_id,
                "tokens": int(self.app.telemetry.total_tokens),
                "cost_usd": round(float(self.app.telemetry.total_cost_usd), 6),
                "budget_report": self.app.spend_ledger.format_budget_report(self.app.config),
                "mcp_servers": mcp_servers,
                "cron_jobs": cron_jobs,
            }
            return 200, "application/json", json.dumps(payload).encode("utf-8")

        if path == "/api/chat" and method == "POST":
            prompt = str(body.get("prompt") or "").strip()
            if not prompt:
                return 400, "application/json", json.dumps({"error": "prompt is required"}).encode("utf-8")
            res = await self.app.run_user_turn(prompt)
            payload = {
                "answer": res.answer,
                "receipts": [r.format_compact(max_chars=500) for r in res.receipts],
                "cost_usd": round(float(self.app.telemetry.total_cost_usd), 6),
                "prompt_tokens": int(self.app.telemetry.total_prompt_tokens),
            }
            return 200, "application/json", json.dumps(payload).encode("utf-8")

        if path == "/api/undo" and method == "GET":
            count = len(getattr(self.app.engine.checkpoints, "_stack", []))
            return 200, "application/json", json.dumps({"checkpoints": count}).encode("utf-8")

        if path == "/api/undo" and method == "POST":
            restored = self.app.engine.undo_last_turn()
            return 200, "application/json", json.dumps({"restored": list(restored)}).encode("utf-8")

        if path == "/api/knowledge" and method == "GET":
            cards = [{"scope": c.scope, "title": c.title, "confidence": c.confidence} for c in self.app.cards.list_cards()]
            pitfalls = [{"scope": p.scope, "title": p.title} for p in self.app.pitfalls.list_pitfalls()]
            skills = self.app.list_all_skills()
            return 200, "application/json", json.dumps({"cards": cards, "pitfalls": pitfalls, "skills": skills}).encode("utf-8")

        if path == "/api/model" and method == "POST":
            target = str(body.get("target") or "").strip()
            msg = await self.app.handle_command(f"/model {target}".strip())
            return 200, "application/json", json.dumps(
                {"provider": self.app.config.active_provider, "model": self.app.config.preferred_model_id or "auto", "message": msg}
            ).encode("utf-8")

        return 404, "application/json", json.dumps({"error": f"Unknown route {method} {path}"}).encode("utf-8")

    async def _handle_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            header_bytes = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            writer.close()
            await writer.wait_closed()
            return
        lines = header_bytes.decode("latin-1", errors="replace").split("\r\n")
        req_parts = (lines[0] if lines else "").split()
        method = req_parts[0] if req_parts else "GET"
        raw_path = req_parts[1] if len(req_parts) > 1 else "/"
        hdrs: dict[str, str] = {}
        content_len = 0
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                hdrs[k.strip().lower()] = v.strip()
                if k.strip().lower() == "content-length":
                    try:
                        content_len = int(v.strip())
                    except ValueError:
                        content_len = 0
        body = await reader.readexactly(content_len) if content_len > 0 else b""
        code, ctype, payload = await self.handle_api(method, raw_path, body, hdrs)
        reason = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found"}.get(code, "OK")
        resp = (
            f"HTTP/1.1 {code} {reason}\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Length: {len(payload)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1") + payload
        writer.write(resp)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def serve_forever(self) -> None:
        server = await asyncio.start_server(self._handle_conn, self.host, self.port)
        token_hint = f"?token={self.auth_token}" if self.auth_token else ""
        print(f"Iris Web UI listening on http://{self.host}:{self.port}/{token_hint}", flush=True)
        async with server:
            await server.serve_forever()
