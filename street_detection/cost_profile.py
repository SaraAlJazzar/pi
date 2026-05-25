"""
Defaults tuned for lower Gemini + ElevenLabs billing while keeping latency reasonable.

Gemini: smaller JPEG + fewer output tokens + optional shorter prompts.
ElevenLabs: cap characters per request; optional skip TTS for low-priority queue items.

Override via environment variables (see each function docstring).
"""
from __future__ import annotations

import os
from typing import Any

import cv2


def gemini_jpeg_quality() -> int:
    """JPEG 45–95; lower = smaller upload, less vision token cost. Default 72."""
    return max(45, min(95, int(os.getenv("GEMINI_JPEG_QUALITY", "72"))))


def gemini_max_output_tokens() -> int:
    """Caps JSON reply length (output tokens). Default 900; raise if JSON truncates."""
    return max(200, min(4096, int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "900"))))


def gemini_text_max_output_tokens() -> int:
    """Caps Gemini text-only Q&A replies (smaller than vision JSON). Default 420."""
    return max(120, min(2048, int(os.getenv("GEMINI_TEXT_MAX_OUTPUT_TOKENS", "420"))))


def gemini_temperature() -> float:
    """Lower = shorter, more deterministic replies. Default 0.25."""
    return max(0.0, min(1.0, float(os.getenv("GEMINI_TEMPERATURE", "0.25"))))


def gemini_compact_prompts() -> bool:
    """Use shorter system prompts (fewer input tokens). Default on; set GEMINI_COMPACT_PROMPTS=0 for full."""
    return os.getenv("GEMINI_COMPACT_PROMPTS", "1").strip().lower() not in ("0", "false", "no")


def gemini_default_api_width() -> int:
    """Resize width before vision API (0 = full frame). Default 512."""
    return max(0, min(1920, int(os.getenv("GEMINI_API_WIDTH", "512"))))


def encode_bgr_for_gemini(frame: Any, *, max_width: int, jpeg_quality: int | None = None) -> bytes:
    """Resize (optional) + JPEG-encode BGR frame for generateContent."""
    q = jpeg_quality if jpeg_quality is not None else gemini_jpeg_quality()
    out = frame
    if max_width > 0:
        h, w = out.shape[:2]
        if w > max_width:
            nh = int(h * (max_width / w))
            out = cv2.resize(out, (max_width, nh), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("JPEG encode failed for Gemini.")
    return jpg.tobytes()


def elevenlabs_max_tts_chars() -> int:
    """Max characters sent to TTS per utterance (tail truncated). Default 420."""
    return max(80, min(5000, int(os.getenv("ELEVENLABS_MAX_CHARS", "420"))))


def elevenlabs_speak_max_priority() -> int:
    """
    Speak TTS only when queue item priority <= this value (see output_schedule CRITICAL=0).
    0 = speak only critical; 1 = critical + warn; 2 = speak everything (default).
    Console print is unchanged.
    """
    return max(0, min(2, int(os.getenv("ELEVENLABS_SPEAK_MAX_PRIORITY", "2"))))


def truncate_tts_text(text: str) -> str:
    text = (text or "").strip()
    cap = elevenlabs_max_tts_chars()
    if len(text) <= cap:
        return text
    return text[: cap - 1] + "…"
