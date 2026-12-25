"""Real `NousResearch/hermes-agent` head-to-head benchmark adapter (Default & Expert-Tuned modes)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor


@dataclass
class RealHermesRunResult:
    """Captured telemetry and output from an actual `hermes-agent` invocation."""

    mode: str  # "default" | "tuned"
    model_id: str
    prompt: str
    answer: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    wall_ms: float = 0.0
    exit_code: int = 0
    timed_out: bool = False
    error: str = ""
    raw_stdout_excerpt: str = ""
    command: list[str] = field(default_factory=list)


def find_hermes_binary(custom_bin: str | None = None) -> str | None:
    """Locate an installed `hermes` CLI binary."""
    if custom_bin:
        p = Path(custom_bin)
        return str(p) if p.is_file() else shutil.which(custom_bin)
    found = shutil.which("hermes")
    if found:
        return found
    temp_cand = Path(tempfile.gettempdir()) / "hermes_bench_venv" / ("Scripts" if os.name == "nt" else "bin") / ("hermes.exe" if os.name == "nt" else "hermes")
    if temp_cand.is_file():
        return str(temp_cand)
    return None


def build_hermes_config_yaml(
    *,
    mode: str,
    model_id: str,
    base_url: str = "https://openrouter.ai/api/v1",
    provider: str = "openrouter",
    temperature: float = 0.2,
    max_turns: int = 12,
) -> str:
    """Generate an isolated `config.yaml` for real `hermes-agent` in `default` or `tuned` mode."""
    lines = [
        "model:",
        f"  default: {model_id}",
        f"  provider: {provider}",
        f"  base_url: {base_url}",
        f"  temperature: {temperature}",
        "agent:",
        f"  max_turns: {max_turns}",
    ]
    if mode == "tuned":
        # Expert-Tuned: prompt caching ON + non-coding toolsets disabled
        lines.extend(
            [
                "  prompt_caching: true",
                "toolsets:",
                "  disabled:",
                "    - browser",
                "    - vision",
                "    - voice",
                "    - cron",
                "    - image_gen",
                "    - tts",
                "    - messaging",
            ]
        )
    else:
        lines.extend(
            [
                "  prompt_caching: false",
            ]
        )
    return "\n".join(lines) + "\n"


def build_hermes_command(
    hermes_bin: str,
    *,
    prompt: str,
    model_id: str,
    mode: str = "default",
    max_turns: int = 12,
) -> list[str]:
    """Construct the CLI command for non-interactive single-query real `hermes-agent` execution."""
    cmd = [
        hermes_bin,
        "chat",
        "-q",
        prompt,
        "-m",
        model_id,
        "--quiet",
        "--max-turns",
        str(max_turns),
    ]
    if mode == "tuned":
        cmd.extend(["-t", "terminal,file"])
    return cmd


_TOKEN_PATTERNS = {
    "prompt": re.compile(r"(?:prompt[_\s]*tokens?|input[_\s]*tokens?)\s*[:=]\s*(\d[\d,]*)", re.IGNORECASE),
    "completion": re.compile(r"(?:completion[_\s]*tokens?|output[_\s]*tokens?)\s*[:=]\s*(\d[\d,]*)", re.IGNORECASE),
    "cached": re.compile(r"(?:cached[_\s]*tokens?|cache[_\s]*read)\s*[:=]\s*(\d[\d,]*)", re.IGNORECASE),
    "cost": re.compile(r"\$\s*(\d+\.\d+)"),
}


def parse_hermes_usage(text: str) -> dict[str, Any]:
    """Extract prompt/completion/cached tokens and dollar cost from Hermes CLI output if present."""
    out: dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0}
    for key, pat in _TOKEN_PATTERNS.items():
        m = pat.search(text or "")
        if m:
            raw = m.group(1).replace(",", "")
            if key == "cost":
                out["cost_usd"] = float(raw)
            else:
                out[f"{key}_tokens"] = int(raw)
    return out


def compute_sha256_manifest(paths: list[Path]) -> dict[str, str]:
    """Compute SHA-256 digests for reproducible benchmark trajectory exports."""
    manifest: dict[str, str] = {}
    for p in sorted(paths, key=lambda x: str(x)):
        if p.is_file():
            manifest[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return manifest


def write_redacted_trajectory(
    out_path: Path,
    payload: dict[str, Any],
    *,
    redactor: SecretRedactor | None = None,
) -> Path:
    """Write a secret-scrubbed benchmark trajectory JSON file."""
    scrub = redactor or DEFAULT_REDACTOR
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, default=str)
    out_path.write_text(scrub.redact_text(raw) + "\n", encoding="utf-8")
    return out_path


class RealHermesRunner:
    """Runs the actual installed `NousResearch/hermes-agent` CLI in an isolated HERMES_HOME."""

    def __init__(
        self,
        hermes_bin: str | None = None,
        *,
        api_key: str = "",
        base_url: str = "https://openrouter.ai/api/v1",
        provider: str = "openrouter",
        timeout_sec: float = 180.0,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.hermes_bin = find_hermes_binary(hermes_bin)
        self.api_key = api_key
        self.base_url = base_url
        self.provider = provider
        self.timeout_sec = timeout_sec
        self.redactor = redactor or DEFAULT_REDACTOR

    @property
    def is_available(self) -> bool:
        return bool(self.hermes_bin)

    def run_task(
        self,
        *,
        prompt: str,
        workspace_dir: Path,
        model_id: str,
        mode: str = "default",
        max_turns: int = 12,
        temperature: float = 0.2,
    ) -> RealHermesRunResult:
        if not self.hermes_bin:
            return RealHermesRunResult(
                mode=mode,
                model_id=model_id,
                prompt=prompt,
                answer="",
                exit_code=-1,
                error="hermes-agent CLI binary not found. Install into an isolated venv or pass --hermes-bin.",
            )
        cmd = build_hermes_command(
            self.hermes_bin,
            prompt=prompt,
            model_id=model_id,
            mode=mode,
            max_turns=max_turns,
        )
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"iris_real_hermes_{mode}_") as tmp_home:
            hermes_home = Path(tmp_home)
            cfg_yaml = build_hermes_config_yaml(
                mode=mode,
                model_id=model_id,
                base_url=self.base_url,
                provider=self.provider,
                temperature=temperature,
                max_turns=max_turns,
            )
            (hermes_home / "config.yaml").write_text(cfg_yaml, encoding="utf-8")
            env = dict(os.environ)
            env["HERMES_HOME"] = str(hermes_home)
            env["NO_COLOR"] = "1"
            if self.api_key:
                env["OPENROUTER_API_KEY"] = self.api_key
                env["OPENAI_API_KEY"] = self.api_key
                env["OPENAI_BASE_URL"] = self.base_url
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workspace_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    check=False,
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
                usage = parse_hermes_usage(combined)
                return RealHermesRunResult(
                    mode=mode,
                    model_id=model_id,
                    prompt=prompt,
                    answer=self.redactor.redact_text((proc.stdout or "").strip()),
                    prompt_tokens=usage["prompt_tokens"],
                    cached_tokens=usage["cached_tokens"],
                    completion_tokens=usage["completion_tokens"],
                    cost_usd=usage["cost_usd"],
                    wall_ms=round(wall_ms, 1),
                    exit_code=proc.returncode,
                    error="" if proc.returncode == 0 else self.redactor.redact_text((proc.stderr or "")[:400]),
                    raw_stdout_excerpt=self.redactor.redact_text(combined[:1200]),
                    command=cmd,
                )
            except subprocess.TimeoutExpired:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                return RealHermesRunResult(
                    mode=mode,
                    model_id=model_id,
                    prompt=prompt,
                    answer="",
                    wall_ms=round(wall_ms, 1),
                    exit_code=-2,
                    timed_out=True,
                    error=f"Timed out after {self.timeout_sec}s",
                    command=cmd,
                )


def to_result_dict(res: RealHermesRunResult) -> dict[str, Any]:
    return asdict(res)


def build_docker_hermes_command(
    workspace_dir: Path,
    *,
    prompt: str,
    model_id: str,
    mode: str = "default",
    image: str = "python:3.14-slim",
) -> list[str]:
    """Build an isolated Python 3.14 Docker command for upstream `NousResearch/hermes-agent`."""
    ws = str(Path(workspace_dir).resolve())
    flags = "-t terminal,file" if mode == "tuned" else ""
    inner = f"pip install -q hermes-agent && hermes chat -q {json.dumps(prompt)} -m {model_id} --quiet {flags}".strip()
    return [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{ws}:/workspace",
        "-w",
        "/workspace",
        image,
        "sh",
        "-c",
        inner,
    ]


def provision_uv_python314_hermes(target_dir: Path, *, repo_url: str = "git+https://github.com/NousResearch/hermes-agent.git") -> dict[str, Any]:
    """Attempt isolated `uv venv --python 3.14` provisioning of upstream `hermes-agent`."""
    uv_bin = shutil.which("uv")
    if not uv_bin:
        return {"ok": False, "error": "uv is not installed on PATH; install uv or use Docker python:3.14-slim."}
    venv_dir = Path(target_dir).resolve() / "hermes_py314"
    r1 = subprocess.run([uv_bin, "venv", "--python", "3.14", str(venv_dir)], capture_output=True, text=True, check=False)
    if r1.returncode != 0:
        return {"ok": False, "error": f"uv venv failed: {(r1.stderr or r1.stdout).strip()[:300]}"}
    py_exe = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    r2 = subprocess.run([uv_bin, "pip", "install", "--python", str(py_exe), repo_url], capture_output=True, text=True, check=False)
    if r2.returncode != 0:
        return {"ok": False, "error": f"uv pip install failed: {(r2.stderr or r2.stdout).strip()[:300]}"}
    hermes_exe = venv_dir / ("Scripts/hermes.exe" if os.name == "nt" else "bin/hermes")
    return {
        "ok": hermes_exe.is_file(),
        "hermes_bin": str(hermes_exe),
        "python_version": "3.14",
        "error": "" if hermes_exe.is_file() else "hermes binary missing after install",
    }
