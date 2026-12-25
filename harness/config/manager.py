"""User home (`~/.iris`) config management & Hermes migration helpers."""

from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path
from typing import Any

from harness.config.settings import HarnessConfig
from harness.config.yaml_simple import dump_yaml, load_yaml

CONFIG_VERSION = 1

DEFAULT_CONFIG_DICT: dict[str, Any] = {
    "_config_version": CONFIG_VERSION,
    "model": {
        "default": "auto",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "provider_sort": None,
        "reasoning": "auto",
        "role_overrides": {},
    },
    "budget": {
        "max_input_price_per_million": 0.40,
        "max_output_price_per_million": 1.20,
        "max_request_fee": 0.0,
        "max_image_fee": 0.0,
        "single_task_cap_usd": 0.05,
        "daily_cap_usd": 0.25,
        "monthly_soft_warn_usd": 0.75,
        "monthly_hard_cap_usd": 1.20,
        "annual_budget_usd": 10.00,
    },
    "providers": {
        "ollama": {
            "enabled": False,
            "base_url": "http://localhost:11434",
            "default_model": "llama3.2",
            "num_ctx": 8192,
        },
        "retries": {
            "max_retries": 3,
            "requests_per_minute": 30.0,
            "http_timeout_sec": 60.0,
        },
    },
    "display": {
        "skin": "iris",
        "tui": True,
        "statusbar": True,
        "timestamps": False,
        "verbose": "normal",
        "personality": None,
    },
    "session": {
        "max_history_pairs": 6,
        "fold_after_turns": 2,
        "fold_threshold_tokens": 3200,
        "max_executor_turns_per_step": 14,
        "max_plan_steps": 3,
    },
    "tools": {
        "sandbox_mode": True,
        "approval_mode": "normal",
        "disabled": [],
    },
    "gateway": {
        "host": "127.0.0.1",
        "port": 8787,
        "auth_token": "",
        "allowed_users": [],
        "allowed_chats": [],
        "platforms": {
            "telegram": {"enabled": False, "poll_interval_sec": 1.5},
            "slack": {"enabled": False, "default_channel": ""},
            "discord": {"enabled": False, "channel_ids": []},
            "webhook": {"enabled": True},
        },
    },
}


def get_iris_home() -> Path:
    """Return the active Iris home directory (`IRIS_HOME` env var or `~/.iris`)."""
    env_home = os.environ.get("IRIS_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".iris").resolve()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce_value(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [] if not inner else [p.strip().strip('"').strip("'") for p in inner.split(",")]
    return s


class ConfigManager:
    """Loads, validates, queries, and atomically writes `~/.iris/config.yaml`."""

    def __init__(self, iris_home: Path | None = None) -> None:
        self.home = (iris_home or get_iris_home()).expanduser().resolve()
        self.config_path = self.home / "config.yaml"
        self.env_path = self.home / ".env"
        self.sessions_dir = self.home / "sessions"
        self.skills_dir = self.home / "skills"
        self.plans_dir = self.home / "plans"
        self.backups_dir = self.home / "backups"
        self.gateway_dir = self.home / "gateway"
        self._data: dict[str, Any] = self.load()

    def ensure_dirs(self) -> None:
        for d in (
            self.home,
            self.sessions_dir,
            self.skills_dir,
            self.plans_dir,
            self.backups_dir,
            self.gateway_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any]:
        if not self.config_path.is_file():
            self._data = copy.deepcopy(DEFAULT_CONFIG_DICT)
            return self._data
        raw = self.config_path.read_text(encoding="utf-8", errors="replace")
        parsed = load_yaml(raw)
        self._data = _deep_merge(DEFAULT_CONFIG_DICT, parsed)
        return self._data

    def save(self, data: dict[str, Any] | None = None) -> Path:
        if data is not None:
            self._data = data
        self.ensure_dirs()
        tmp = self.config_path.with_suffix(".yaml.tmp")
        tmp.write_text(dump_yaml(self._data), encoding="utf-8")
        tmp.replace(self.config_path)
        return self.config_path

    @property
    def data(self) -> dict[str, Any]:
        return self._data

    def path(self) -> Path:
        return self.config_path

    def show(self) -> str:
        return dump_yaml(self._data)

    def get(self, dotpath: str, default: Any = None) -> Any:
        cur: Any = self._data
        for part in dotpath.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur

    def set(self, dotpath: str, value: Any, *, save: bool = True) -> Any:
        if isinstance(value, str):
            value = _coerce_value(value)
        parts = [p for p in dotpath.split(".") if p]
        if not parts:
            raise ValueError("Configuration key cannot be empty.")
        cur = self._data
        for part in parts[:-1]:
            if part not in cur or not isinstance(cur[part], dict):
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = value
        if save:
            self.save()
        return value

    def check(self) -> list[str]:
        """Validate config values and return a list of warning/error strings."""
        issues: list[str] = []
        budget = self._data.get("budget") or {}
        if float(budget.get("max_input_price_per_million", 0)) < 0:
            issues.append("budget.max_input_price_per_million must be >= 0")
        if float(budget.get("max_output_price_per_million", 0)) < 0:
            issues.append("budget.max_output_price_per_million must be >= 0")
        if float(budget.get("single_task_cap_usd", 0)) <= 0:
            issues.append("budget.single_task_cap_usd should be > 0")
        if float(budget.get("daily_cap_usd", 0)) < float(budget.get("single_task_cap_usd", 0)):
            issues.append("budget.daily_cap_usd is less than budget.single_task_cap_usd")
        gw = self._data.get("gateway") or {}
        port = int(gw.get("port", 8787))
        if not (1 <= port <= 65535):
            issues.append(f"gateway.port ({port}) must be between 1 and 65535")
        approval = str((self._data.get("tools") or {}).get("approval_mode", "normal"))
        if approval not in ("strict", "normal", "yolo"):
            issues.append(f"tools.approval_mode '{approval}' must be strict, normal, or yolo")
        return issues

    def apply_to_harness_config(self, cfg: HarnessConfig) -> HarnessConfig:
        """Apply loaded YAML settings onto a HarnessConfig instance."""
        model = self._data.get("model") or {}
        if model.get("provider"):
            cfg.active_provider = str(model["provider"]).strip().lower()
        default_model = model.get("default")
        if default_model and str(default_model).lower() != "auto":
            cfg.preferred_model_id = str(default_model)
        if model.get("base_url"):
            cfg.openrouter_base_url = str(model["base_url"])
        if model.get("provider_sort"):
            cfg.provider_sort = str(model["provider_sort"])
        if isinstance(model.get("role_overrides"), dict):
            cfg.role_model_overrides = {str(k): str(v) for k, v in model["role_overrides"].items() if v}

        providers_cfg = self._data.get("providers") or {}
        custom_urls = providers_cfg.get("custom_urls")
        if isinstance(custom_urls, dict):
            cfg.provider_base_urls = {str(k).lower(): str(v) for k, v in custom_urls.items() if v}

        budget = self._data.get("budget") or {}
        for k in (
            "max_input_price_per_million",
            "max_output_price_per_million",
            "max_request_fee",
            "max_image_fee",
            "single_task_cap_usd",
            "daily_cap_usd",
            "monthly_soft_warn_usd",
            "monthly_hard_cap_usd",
            "annual_budget_usd",
        ):
            if k in budget and budget[k] is not None:
                setattr(cfg, k, float(budget[k]))

        providers = self._data.get("providers") or {}
        ollama = providers.get("ollama") or {}
        if "enabled" in ollama:
            cfg.enable_ollama_fallback = bool(ollama["enabled"])
        if ollama.get("base_url"):
            cfg.ollama_base_url = str(ollama["base_url"])
        if ollama.get("default_model"):
            cfg.ollama_default_model = str(ollama["default_model"])
        if ollama.get("num_ctx") is not None:
            cfg.ollama_num_ctx = int(ollama["num_ctx"])
        retries = providers.get("retries") or {}
        if "max_retries" in retries:
            cfg.max_retries = int(retries["max_retries"])
        if "requests_per_minute" in retries:
            cfg.requests_per_minute = float(retries["requests_per_minute"])
        if "http_timeout_sec" in retries:
            cfg.http_timeout_sec = float(retries["http_timeout_sec"])

        sess = self._data.get("session") or {}
        for k in ("fold_after_turns", "fold_threshold_tokens", "max_executor_turns_per_step", "max_plan_steps"):
            if k in sess and sess[k] is not None:
                setattr(cfg, k, int(sess[k]))

        tools = self._data.get("tools") or {}
        if "sandbox_mode" in tools:
            cfg.sandbox_mode = bool(tools["sandbox_mode"])
        return cfg

    def import_from_hermes(self, hermes_home: Path | None = None) -> dict[str, Any]:
        """Import compatible settings and SKILL.md playbooks from a Hermes home directory."""
        src = (hermes_home or (Path.home() / ".hermes")).expanduser().resolve()
        summary: dict[str, Any] = {
            "source": str(src),
            "found": src.is_dir(),
            "imported_keys": [],
            "imported_skills": [],
        }
        if not src.is_dir():
            return summary

        self.ensure_dirs()
        cfg_file = src / "config.yaml"
        if not cfg_file.is_file():
            cfg_file = src / "cli-config.yaml"
        if cfg_file.is_file():
            hdata = load_yaml(cfg_file.read_text(encoding="utf-8", errors="replace"))
            # Map common Hermes keys cleanly
            model_val = hdata.get("model")
            if isinstance(model_val, dict):
                default_m = model_val.get("default") or model_val.get("model")
                if default_m:
                    self.set("model.default", str(default_m), save=False)
                    summary["imported_keys"].append("model.default")
                if model_val.get("provider"):
                    self.set("model.provider", str(model_val["provider"]), save=False)
                    summary["imported_keys"].append("model.provider")
            elif isinstance(model_val, str) and model_val.strip():
                self.set("model.default", model_val.strip(), save=False)
                summary["imported_keys"].append("model.default")

            display_val = hdata.get("display")
            if isinstance(display_val, dict):
                for key in ("skin", "personality", "timestamps"):
                    if key in display_val and display_val[key] is not None:
                        self.set(f"display.{key}", display_val[key], save=False)
                        summary["imported_keys"].append(f"display.{key}")

            if summary["imported_keys"]:
                self.save()

        src_skills = src / "skills"
        if src_skills.is_dir():
            for child in sorted(src_skills.iterdir()):
                if child.is_dir() and (child / "SKILL.md").is_file():
                    dst_skill = self.skills_dir / child.name
                    if not dst_skill.exists():
                        shutil.copytree(child, dst_skill)
                        summary["imported_skills"].append(child.name)
        return summary
