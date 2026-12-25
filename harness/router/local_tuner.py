"""Scale-agnostic adaptive hardware & cloud endpoint profiler (`iris doctor --tune`)."""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

_LOCAL_SERVER_ENDPOINTS: tuple[tuple[str, str, str], ...] = (
    ("ollama", "Ollama", "http://localhost:11434/api/tags"),
    ("lmstudio", "LM Studio", "http://127.0.0.1:1234/v1/models"),
    ("llamacpp", "llama.cpp", "http://127.0.0.1:8080/v1/models"),
    ("vllm", "vLLM", "http://127.0.0.1:8000/v1/models"),
)


@dataclass
class HardwareProfile:
    """Detected compute capabilities and adaptive context/folding recommendations."""

    os_name: str
    hardware_tier: str = "edge"  # "edge" | "workstation" | "server" | "cloud"
    gpu_name: str = ""
    gpu_vendor: str = "none"  # "nvidia" | "apple" | "amd" | "intel" | "none"
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    ram_total_mb: int = 0
    recommended_num_ctx: int = 8_192
    recommended_fold_threshold: int = 4_096
    recommended_models: list[str] = field(default_factory=list)
    local_servers: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_local_tuning(vram_total_mb: int) -> tuple[int, int, list[str]]:
    """Return `(recommended_num_ctx, recommended_fold_threshold, recommended_models)` across all tiers."""
    tier, ctx, fold, models = compute_tier_and_tuning(vram_total_mb)
    _ = tier
    return ctx, fold, models


def compute_tier_and_tuning(vram_total_mb: int) -> tuple[str, int, int, list[str]]:
    """Scale-agnostic adaptive tiering: Edge (4-8GB) -> Workstation (12-32GB) -> Server (48-192GB+)."""
    if vram_total_mb < 10_000:
        return (
            "edge",
            8_192,
            4_096,
            ["qwen2.5-coder:7b", "llama3.1:8b"],
        )
    if vram_total_mb < 18_000:
        return (
            "workstation",
            16_384,
            8_192,
            ["qwen2.5-coder:7b", "qwen2.5-coder:14b-q4_K_M", "qwen3:8b"],
        )
    if vram_total_mb < 40_000:
        return (
            "workstation",
            32_768,
            14_000,
            ["qwen2.5-coder:14b", "qwen2.5-coder:32b-q4_K_M"],
        )
    if vram_total_mb < 96_000:
        return (
            "server",
            65_536,
            24_000,
            ["qwen2.5-coder:32b", "deepseek-r1:32b"],
        )
    return (
        "server",
        131_072,
        24_000,
        ["qwen3-coder:480b", "deepseek-v3"],
    )


def _probe_nvidia() -> tuple[str, int, int] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        name = parts[0] if parts else "NVIDIA GPU"
        total = int(float(parts[1])) if len(parts) > 1 else 0
        free = int(float(parts[2])) if len(parts) > 2 else total
        return name, total, free
    except Exception:  # noqa: BLE001
        return None


def _probe_windows_ram_mb() -> int:
    if os.name != "nt":
        return 0
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            return int(proc.stdout.strip()) // (1024 * 1024)
    except Exception:  # noqa: BLE001
        pass
    return 0


def _probe_apple_unified_mb() -> int:
    if platform.system().lower() != "darwin":
        return 0
    try:
        proc = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3.0, check=False)
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            return int(proc.stdout.strip()) // (1024 * 1024)
    except Exception:  # noqa: BLE001
        pass
    return 0


def probe_local_servers(*, timeout_sec: float = 1.0) -> list[dict[str, Any]]:
    """Probe Ollama, LM Studio, llama.cpp, and vLLM local HTTP endpoints."""
    found: list[dict[str, Any]] = []
    for provider_id, label, url in _LOCAL_SERVER_ENDPOINTS:
        try:
            resp = httpx.get(url, timeout=timeout_sec)
            if resp.status_code == 200:
                data = resp.json() if resp.text.strip().startswith("{") else {}
                models_raw = data.get("models") or data.get("data") or []
                names = [
                    str(m.get("name") or m.get("id"))
                    for m in models_raw
                    if isinstance(m, dict) and (m.get("name") or m.get("id"))
                ]
                found.append(
                    {
                        "provider": provider_id,
                        "label": label,
                        "url": url,
                        "online": True,
                        "models": names[:10],
                    }
                )
                continue
        except Exception:  # noqa: BLE001
            pass
        found.append({"provider": provider_id, "label": label, "url": url, "online": False, "models": []})
    return found


def detect_hardware(*, probe_servers: bool = True) -> HardwareProfile:
    """Detect OS, GPU/VRAM/Unified Memory, system RAM, and compute adaptive tuning."""
    sys_name = platform.system()
    gpu_name = ""
    gpu_vendor = "none"
    vram_total = 0
    vram_free = 0
    ram_total = 0

    nv = _probe_nvidia()
    if nv is not None:
        gpu_name, vram_total, vram_free = nv
        gpu_vendor = "nvidia"
    elif sys_name.lower() == "darwin":
        ram_total = _probe_apple_unified_mb()
        if ram_total > 0:
            gpu_name = "Apple Silicon Unified Memory"
            gpu_vendor = "apple"
            vram_total = int(ram_total * 0.7)
            vram_free = vram_total

    if ram_total == 0:
        if os.name == "nt":
            ram_total = _probe_windows_ram_mb()
        elif os.path.exists("/proc/meminfo"):
            try:
                for ln in open("/proc/meminfo", encoding="utf-8"):
                    if ln.startswith("MemTotal:"):
                        ram_total = int(ln.split()[1]) // 1024
                        break
            except OSError:
                pass

    tier, rec_ctx, rec_fold, rec_models = compute_tier_and_tuning(vram_total)
    servers = probe_local_servers() if probe_servers else []
    return HardwareProfile(
        os_name=sys_name,
        hardware_tier=tier,
        gpu_name=gpu_name,
        gpu_vendor=gpu_vendor,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        ram_total_mb=ram_total,
        recommended_num_ctx=rec_ctx,
        recommended_fold_threshold=rec_fold,
        recommended_models=rec_models,
        local_servers=servers,
    )


def format_doctor_hardware_report(profile: HardwareProfile) -> str:
    """Render concise scale-agnostic hardware & cloud profiler report for `iris doctor`."""
    gpu_str = (
        f"{profile.gpu_name} ({profile.vram_total_mb} MiB total, {profile.vram_free_mb} MiB free)"
        if profile.gpu_name
        else "None detected (CPU / cloud mode)"
    )
    lines = [
        f"  OS:            {profile.os_name}",
        f"  Profile tier:  {profile.hardware_tier}",
        f"  GPU/VRAM:      {gpu_str}",
        f"  System RAM:    {profile.ram_total_mb} MiB" if profile.ram_total_mb else "  System RAM:    unknown",
        f"  Smart num_ctx: {profile.recommended_num_ctx} (fold threshold: {profile.recommended_fold_threshold})",
        f"  Rec. models:   {', '.join(profile.recommended_models)}",
        "  Cloud APIs:    128K-2M context supported (use --budget standard|high|unlimited)",
        "  Local servers:",
    ]
    for srv in profile.local_servers:
        status = f"ONLINE ({len(srv['models'])} models)" if srv["online"] else "offline"
        lines.append(f"    - {srv['label']:10s} [{srv['provider']}] {status}")
    return "\n".join(lines)


def apply_tuning_to_config(config_manager: Any, profile: HardwareProfile) -> dict[str, Any]:
    """Persist adaptive `num_ctx` and `fold_threshold_tokens` into `~/.iris/config.yaml`."""
    config_manager.set("providers.ollama.num_ctx", int(profile.recommended_num_ctx), save=False)
    config_manager.set("session.fold_threshold_tokens", int(profile.recommended_fold_threshold), save=False)
    config_manager.save()
    return {
        "providers.ollama.num_ctx": int(profile.recommended_num_ctx),
        "session.fold_threshold_tokens": int(profile.recommended_fold_threshold),
    }
