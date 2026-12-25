"""Unit tests for Phase 3.3 (`iris ui`) and Phase 4.1 (`iris auth google`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from harness.cli.app import HarnessApp
from harness.cli.main import build_parser
from harness.core.engine import EngineResult
from harness.core.executor import StepReceipt
from harness.core.triage import ExecutionPath
from harness.router.google_auth import clear_google_auth, detect_google_auth, save_google_auth
from harness.ui.server import IrisWebUI


def test_web_ui_routes_and_token_auth(tmp_path: Path) -> None:
    app = HarnessApp(workspace_dir=tmp_path, iris_home=tmp_path / ".iris")

    async def _fake_turn(prompt: str, **kwargs):
        return EngineResult(
            path=ExecutionPath.FAST,
            answer=f"Echo: {prompt}",
            receipts=[StepReceipt(step_index=1, profile="builder", objective=prompt, summary="ok")],
        )

    app.run_user_turn = _fake_turn  # type: ignore[method-assign]
    ui = IrisWebUI(app, auth_token="secret-tok")

    async def _run() -> None:
        # Unauthorized requests rejected
        code, _, _ = await ui.handle_api("GET", "/api/status")
        assert code == 401
        code_html, _, _ = await ui.handle_api("GET", "/")
        assert code_html == 401

        # Query token & Bearer token succeed
        code_ok, ctype, html = await ui.handle_api("GET", "/?token=secret-tok")
        assert code_ok == 200 and "text/html" in ctype and b"Iris Agent" in html

        hdrs = {"Authorization": "Bearer secret-tok"}
        code_st, _, body_st = await ui.handle_api("GET", "/api/status", headers=hdrs)
        assert code_st == 200
        from harness import __version__

        assert json.loads(body_st)["version"] == __version__

        code_ch, _, body_ch = await ui.handle_api(
            "POST", "/api/chat", body_bytes=json.dumps({"prompt": "hi"}).encode("utf-8"), headers=hdrs
        )
        assert code_ch == 200 and json.loads(body_ch)["answer"] == "Echo: hi"

        code_kb, _, body_kb = await ui.handle_api("GET", "/api/knowledge", headers=hdrs)
        assert code_kb == 200 and "skills" in json.loads(body_kb)

        code_u, _, body_u = await ui.handle_api("POST", "/api/undo", headers=hdrs)
        assert code_u == 200 and isinstance(json.loads(body_u)["restored"], list)

        code_m, _, body_m = await ui.handle_api(
            "POST", "/api/model", body_bytes=json.dumps({"target": "groq:llama-3.3-70b-versatile"}).encode("utf-8"), headers=hdrs
        )
        assert code_m == 200 and json.loads(body_m)["provider"] == "groq"

    asyncio.run(_run())


def test_google_auth_save_detect_clear(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    home = tmp_path / ".iris"
    assert detect_google_auth(home).authenticated is False

    save_google_auth(home, api_key="AIzaSyDummyTestKey12345", account_hint="test-acct")
    st = detect_google_auth(home)
    assert st.authenticated is True and st.credential_type == "api_key" and st.account_hint == "test-acct"
    assert clear_google_auth(home) is True

    adc = tmp_path / "adc.json"
    adc.write_text("{}", encoding="utf-8")
    save_google_auth(home, adc_path=str(adc))
    st2 = detect_google_auth(home)
    assert st2.authenticated is True and st2.credential_type == "adc"


def test_cli_ui_and_auth_parsers() -> None:
    p = build_parser()
    ui_args = p.parse_args(["ui", "--port", "9090", "--token", "abc"])
    assert ui_args.command == "ui" and ui_args.port == 9090 and ui_args.token == "abc"
    auth_args = p.parse_args(["auth", "google", "status"])
    assert auth_args.command == "auth" and auth_args.auth_provider == "google"
