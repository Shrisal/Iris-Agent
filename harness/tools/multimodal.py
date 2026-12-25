"""Multimodal attachments (`/attach`) and optional Voice I/O (`[voice]` extra)."""

from __future__ import annotations

import base64
import importlib.util
import mimetypes
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


@dataclass
class Attachment:
    """Loaded image, PDF, or text attachment ready for multimodal prompts."""

    kind: str  # "image" | "pdf" | "text"
    path: str
    mime_type: str
    size_bytes: int
    data_uri: str = ""
    text_excerpt: str = ""


def load_attachment(path: Path | str, *, max_bytes: int = 5_000_000) -> Attachment:
    """Load an image (base64 data URI) or document excerpt safely."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Attachment not found: {p}")
    size = p.stat().st_size
    if size > max_bytes:
        raise ValueError(f"Attachment '{p.name}' ({size} bytes) exceeds cap ({max_bytes} bytes).")

    ext = p.suffix.lower()
    mime = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
    if ext in _IMAGE_EXTS:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return Attachment(
            kind="image",
            path=str(p),
            mime_type=mime if mime.startswith("image/") else f"image/{ext.lstrip('.')}",
            size_bytes=size,
            data_uri=f"data:{mime};base64,{b64}",
        )
    if ext == ".pdf":
        return Attachment(
            kind="pdf",
            path=str(p),
            mime_type="application/pdf",
            size_bytes=size,
            text_excerpt=f"[PDF attachment: {p.name}, {size} bytes]",
        )
    text = p.read_text(encoding="utf-8", errors="replace")[:8_000]
    return Attachment(
        kind="text",
        path=str(p),
        mime_type=mime,
        size_bytes=size,
        text_excerpt=text,
    )


def format_multimodal_blocks(prompt: str, attachments: list[Attachment]) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal content blocks for a prompt and attachments."""
    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for att in attachments:
        if att.kind == "image" and att.data_uri:
            blocks.append({"type": "image_url", "image_url": {"url": att.data_uri}})
        elif att.text_excerpt:
            blocks.append({"type": "text", "text": f"[Attached {att.kind}: {Path(att.path).name}]\n{att.text_excerpt}"})
    return blocks


class VoiceEngine:
    """Optional zero-bloat voice input/output adapter (`faster-whisper` + Windows SAPI / Piper)."""

    def status(self) -> dict[str, Any]:
        has_whisper = importlib.util.find_spec("faster_whisper") is not None
        has_piper = importlib.util.find_spec("piper") is not None
        has_sapi = os.name == "nt"
        return {
            "stt_faster_whisper": has_whisper,
            "tts_piper": has_piper,
            "tts_windows_sapi": has_sapi,
            "ready_stt": has_whisper,
            "ready_tts": has_piper or has_sapi,
            "install_hint": 'pip install "iris-agent[voice]"',
        }

    def speak(self, text: str) -> str:
        cleaned = (text or "").strip()[:500]
        if not cleaned:
            return "Nothing to speak."
        if os.name == "nt":
            safe = cleaned.replace("'", "''")
            cmd = [
                "powershell",
                "-NoProfile",
                "-Command",
                f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20.0, check=False)
            return "Spoken via Windows SAPI." if proc.returncode == 0 else f"TTS failed: {proc.stderr.strip()}"
        return 'Voice TTS unavailable on this OS. Install optional extra: pip install "iris-agent[voice]"'

    def transcribe(self, audio_path: Path | str) -> str:
        if importlib.util.find_spec("faster_whisper") is None:
            return 'Voice STT unavailable. Install optional extra: pip install "iris-agent[voice]"'
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        model = WhisperModel("tiny", device="cpu", compute_type="int8")
        segments, _info = model.transcribe(str(audio_path))
        return " ".join(seg.text.strip() for seg in segments).strip()
