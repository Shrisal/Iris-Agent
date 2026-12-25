"""Direct Google Gemini OAuth / ADC credential helper (`iris auth google`)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from harness.context.redactor import DEFAULT_REDACTOR


@dataclass
class GoogleAuthStatus:
    authenticated: bool
    source: str = ""
    credential_type: str = "none"  # "api_key" | "oauth_token" | "adc" | "none"
    account_hint: str = ""
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_adc_candidates() -> list[Path]:
    cands: list[Path] = []
    env_adc = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if env_adc:
        cands.append(Path(env_adc))
    if os.name == "nt":
        appdata = os.environ.get("APPDATA", "")
        if appdata:
            cands.append(Path(appdata) / "gcloud" / "application_default_credentials.json")
    cands.append(Path.home() / ".config" / "gcloud" / "application_default_credentials.json")
    return cands


def detect_google_auth(iris_home: Path) -> GoogleAuthStatus:
    """Detect active Google credentials from env, `~/.iris/google_auth.json`, or gcloud ADC."""
    for env_key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_key, "").strip()
        if val:
            DEFAULT_REDACTOR.register(val)
            return GoogleAuthStatus(
                authenticated=True,
                source=f"env:{env_key}",
                credential_type="api_key",
                account_hint=f"{val[:4]}...{val[-2:]}" if len(val) >= 8 else "***",
            )

    auth_file = Path(iris_home) / "google_auth.json"
    if auth_file.is_file():
        try:
            data = json.loads(auth_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if data.get("api_key"):
                    DEFAULT_REDACTOR.register(str(data["api_key"]))
                    return GoogleAuthStatus(True, "iris_google_auth", "api_key", str(data.get("account_hint") or "saved key"), str(auth_file))
                if data.get("access_token"):
                    DEFAULT_REDACTOR.register(str(data["access_token"]))
                    return GoogleAuthStatus(True, "iris_google_auth", "oauth_token", str(data.get("account_hint") or "oauth"), str(auth_file))
                if data.get("adc_path") and Path(str(data["adc_path"])).is_file():
                    return GoogleAuthStatus(True, "iris_google_auth", "adc", str(data.get("account_hint") or "adc"), str(data["adc_path"]))
        except (OSError, json.JSONDecodeError):
            pass

    for cand in _default_adc_candidates():
        if cand.is_file():
            return GoogleAuthStatus(True, "gcloud_adc", "adc", cand.name, str(cand))

    return GoogleAuthStatus(authenticated=False)


def save_google_auth(
    iris_home: Path,
    *,
    api_key: str = "",
    access_token: str = "",
    adc_path: str = "",
    account_hint: str = "",
) -> Path:
    """Persist Google credentials atomically to `~/.iris/google_auth.json`."""
    home = Path(iris_home)
    home.mkdir(parents=True, exist_ok=True)
    target = home / "google_auth.json"
    payload: dict[str, Any] = {}
    if api_key:
        DEFAULT_REDACTOR.register(api_key)
        payload["api_key"] = api_key.strip()
        payload["credential_type"] = "api_key"
    elif access_token:
        DEFAULT_REDACTOR.register(access_token)
        payload["access_token"] = access_token.strip()
        payload["credential_type"] = "oauth_token"
    elif adc_path:
        payload["adc_path"] = str(Path(adc_path).expanduser().resolve())
        payload["credential_type"] = "adc"
    else:
        raise ValueError("Provide one of api_key, access_token, or adc_path.")
    if account_hint:
        payload["account_hint"] = account_hint.strip()

    fd, tmp_name = tempfile.mkstemp(dir=str(home), prefix=".gauth_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
        if os.name != "nt":
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
    return target


def clear_google_auth(iris_home: Path) -> bool:
    target = Path(iris_home) / "google_auth.json"
    if target.is_file():
        target.unlink()
        return True
    return False
