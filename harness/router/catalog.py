"""OpenRouter live catalog discovery and capability tagging.

Queries:
  - GET /api/v1/models/user (authenticated; falls back to /api/v1/models only if 404/unauthenticated)
Filters strictly through BillingFirewall Lock 1 and builds ranked shortlists per Role.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from harness.config.settings import HarnessConfig
from harness.router.firewall import BillingFirewall
from harness.router.models import ModelInfo, Role


def _parse_cost(raw: Any, *, default_if_missing: float = 0.0) -> float:
    """Parse an OpenRouter pricing field safely; unknown/unparseable returns -1.0."""
    if raw is None or raw == "":
        return default_if_missing
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return -1.0
    if val < 0:
        return -1.0
    return val


_NON_CHAT_KEYWORDS = (
    "openrouter/free",
    "openrouter/auto",
    "openrouter/bodybuilder",
    "guard",
    "moderation",
    "shield",
    "embed",
    "rerank",
    "stt",
    "tts",
    "whisper",
    "krea",
    "flux",
    "sdxl",
    "stable-diffusion",
    "dall-e",
    "midjourney",
    "inworld",
    "image-gen",
    "audio",
    "voice",
    "video",
    "decider",
)


def is_genuine_chat_model(model_id: str, raw_meta: dict[str, Any] | None = None) -> bool:
    """Exclude meta-routers, guard classifiers, embeddings, and non-text endpoints."""
    low_id = (model_id or "").lower()
    if any(kw in low_id for kw in _NON_CHAT_KEYWORDS):
        return False

    if isinstance(raw_meta, dict):
        arch = raw_meta.get("architecture")
        if isinstance(arch, dict):
            out_mods = arch.get("output_modalities")
            if isinstance(out_mods, list) and out_mods:
                mods_lower = {str(m).lower() for m in out_mods}
                if "text" not in mods_lower:
                    return False
            modality = str(arch.get("modality") or "").lower()
            if "->" in modality:
                out_side = modality.split("->", 1)[1]
                if "text" not in out_side:
                    return False
        name_low = str(raw_meta.get("name") or "").lower()
        if any(
            kw in name_low
            for kw in ("embedding", "moderation", "guard", "tts", "stt", "text-to-speech", "speech-to-text")
        ):
            return False
    return True


def _tag_capabilities(model: ModelInfo) -> None:
    """Heuristically tag reasoning, native tool support, and speed score."""
    mid = model.model_id.lower()
    params = {p.lower() for p in model.raw_supported_params}

    model.supports_native_tools = "tools" in params or "tool_choice" in params
    _HYBRID_REASON_KEYS = ("deepseek-v3.2", "deepseek-r1", "-r1", "qwq", "thinking", "o1", "o3")
    model.supports_reasoning = any(kw in mid for kw in _HYBRID_REASON_KEYS) or "reasoning" in params
    model.is_hybrid_reasoning = ("reasoning" in params) and any(kw in mid for kw in _HYBRID_REASON_KEYS)

    if any(kw in mid for kw in ("mini", "flash", "lite", "small", "nano", "turbo", "8b", "9b", "7b", "3b", "4b")):
        model.speed_score = 0.9
    elif any(kw in mid for kw in ("70b", "72b", "120b", "235b", "405b", "671b")):
        model.speed_score = 0.45
    else:
        model.speed_score = 0.65


def rank_models_for_role(models: list[ModelInfo], role: Role) -> list[ModelInfo]:
    """Return a role-optimized ordered copy of qualifying models."""

    def score(m: ModelInfo) -> tuple[float, int]:
        ctx_bonus = min(m.context_length / 128_000.0, 1.0)
        tool_bonus = 1.0 if m.supports_native_tools else 0.0
        reason_bonus = 1.0 if m.supports_reasoning else 0.0
        if role == Role.PLANNER:
            val = reason_bonus * 3.0 + ctx_bonus * 1.5 + m.speed_score * 0.5
        elif role == Role.EXECUTOR:
            val = tool_bonus * 3.5 + m.speed_score * 1.2 + ctx_bonus * 1.0 + reason_bonus * 0.5
        elif role == Role.VERIFIER:
            val = reason_bonus * 2.5 + tool_bonus * 1.5 + ctx_bonus * 1.0 + m.speed_score * 0.5
        else:  # LIBRARIAN
            val = m.speed_score * 3.0 + ctx_bonus * 1.5 + reason_bonus * 0.5
        return (val, m.context_length)

    return sorted(models, key=score, reverse=True)


@dataclass
class CatalogReport:
    """Summary of a live OpenRouter catalog discovery pass."""

    total_user_models: int = 0
    qualifying_models: list[ModelInfo] = field(default_factory=list)
    rejected_over_ceiling: int = 0
    used_endpoint: str = ""
    fetched_at: float = 0.0
    shortlists: dict[Role, list[ModelInfo]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def build_shortlists(self) -> None:
        self.shortlists = {
            role: rank_models_for_role(self.qualifying_models, role)
            for role in Role
        }


class CatalogDiscovery:
    """Discovers and filters OpenRouter models strictly via Lock 1."""

    def __init__(self, config: HarnessConfig, firewall: BillingFirewall, api_key: str | None) -> None:
        self.config = config
        self.firewall = firewall
        self.api_key = api_key
        self._last_report: CatalogReport | None = None

    @property
    def last_report(self) -> CatalogReport | None:
        return self._last_report

    def is_stale(self) -> bool:
        if self._last_report is None:
            return True
        return (time.monotonic() - self._last_report.fetched_at) > self.config.catalog_ttl_sec

    @property
    def cache_path(self) -> Path | None:
        if self.config.data_dir is None:
            return None
        return self.config.data_dir / "catalog_cache.json"

    def save_disk_cache(self, report: CatalogReport) -> None:
        """Persist qualifying models to disk with wall-clock timestamp."""
        path = self.cache_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "saved_at_wall": time.time(),
                "used_endpoint": report.used_endpoint,
                "total_user_models": report.total_user_models,
                "rejected_over_ceiling": report.rejected_over_ceiling,
                "qualifying_models": [asdict(m) for m in report.qualifying_models],
            }
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def load_disk_cache(self) -> CatalogReport | None:
        """Load disk cache if within TTL, re-validating EVERY model through Lock 1."""
        path = self.cache_path
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            age = time.time() - float(data.get("saved_at_wall") or 0.0)
            if age < 0 or age > self.config.catalog_ttl_sec:
                return None
            models: list[ModelInfo] = []
            for raw_m in data.get("qualifying_models", []):
                info = ModelInfo(**raw_m)
                if not is_genuine_chat_model(info.model_id):
                    continue
                if self.firewall.allows_model(info):
                    models.append(info)
            if not models:
                return None
            report = CatalogReport(
                total_user_models=int(data.get("total_user_models") or len(models)),
                qualifying_models=models,
                rejected_over_ceiling=int(data.get("rejected_over_ceiling") or 0),
                used_endpoint=str(data.get("used_endpoint") or "disk_cache"),
                fetched_at=time.monotonic(),
            )
            report.build_shortlists()
            self._last_report = report
            return report
        except (OSError, ValueError, TypeError, KeyError):
            return None

    async def discover(self, client: httpx.AsyncClient | None = None) -> CatalogReport:
        """Fetch authenticated user models from OpenRouter and apply Lock 1."""
        owns_client = client is None
        http = client or httpx.AsyncClient(timeout=self.config.http_timeout_sec)
        try:
            headers = {"Accept": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            base = self.config.openrouter_base_url.rstrip("/")
            user_url = f"{base}/models/user"
            used_endpoint = user_url
            resp = await http.get(user_url, headers=headers)
            if resp.status_code in (401, 403, 404) and self.api_key is None:
                fallback_url = f"{base}/models"
                used_endpoint = fallback_url
                resp = await http.get(fallback_url, headers=headers)
            resp.raise_for_status()
            user_data = resp.json().get("data", [])

            report = self.build_report_from_payloads(user_data, used_endpoint=used_endpoint)
            self._last_report = report
            return report
        finally:
            if owns_client:
                await http.aclose()

    def build_report_from_payloads(
        self,
        user_models_data: list[dict[str, Any]],
        used_endpoint: str = "models/user",
    ) -> CatalogReport:
        """Filter user models through chat-model check and Lock 1 price ceilings."""
        report = CatalogReport(
            total_user_models=len(user_models_data),
            used_endpoint=used_endpoint,
            fetched_at=time.monotonic(),
        )

        for raw in user_models_data:
            if not isinstance(raw, dict):
                continue
            model_id = str(raw.get("id") or "").strip()
            if not model_id:
                continue

            pricing = raw.get("pricing") if isinstance(raw.get("pricing"), dict) else {}
            prompt_cost = _parse_cost(pricing.get("prompt"), default_if_missing=-1.0)
            completion_cost = _parse_cost(pricing.get("completion"), default_if_missing=-1.0)
            request_cost = _parse_cost(pricing.get("request"), default_if_missing=0.0)
            image_cost = _parse_cost(pricing.get("image"), default_if_missing=0.0)

            info = ModelInfo(
                model_id=model_id,
                name=str(raw.get("name") or model_id),
                provider="openrouter",
                context_length=int(raw.get("context_length") or 8192),
                prompt_cost=prompt_cost,
                completion_cost=completion_cost,
                request_cost=request_cost,
                image_cost=image_cost,
                description=str(raw.get("description") or ""),
                raw_supported_params=list(raw.get("supported_parameters") or []),
            )
            _tag_capabilities(info)

            if not is_genuine_chat_model(model_id, raw):
                report.notes.append(f"Filtered non-chat endpoint: {model_id}")
                continue

            if not self.firewall.allows_model(info):
                report.rejected_over_ceiling += 1
                continue

            report.qualifying_models.append(info)

        report.build_shortlists()
        return report
