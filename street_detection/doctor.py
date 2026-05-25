from __future__ import annotations

import shutil


def check_runtime() -> dict[str, bool]:
    return {
        "mpv": shutil.which("mpv") is not None,
        "ffplay": shutil.which("ffplay") is not None,
        "espeak_ng": shutil.which("espeak-ng") is not None,
        "speech_recognition": _has("speech_recognition"),
        "pyaudio": _has("pyaudio"),
    }


def _has(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False
