"""Shared ElevenLabs TTS (used by voice_assistant and optional gemini live --speak)."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import requests

from .cost_profile import truncate_tts_text
from .redact import redact_secrets

_PLAY_LOCK = threading.Lock()
_CURRENT_PLAYER: subprocess.Popen | None = None
_CURRENT_AUDIO_PATH: str | None = None


def stop_current_playback() -> None:
    global _CURRENT_PLAYER, _CURRENT_AUDIO_PATH
    with _PLAY_LOCK:
        p = _CURRENT_PLAYER
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
        _CURRENT_PLAYER = None
        old = _CURRENT_AUDIO_PATH
        _CURRENT_AUDIO_PATH = None
    if old:
        try:
            os.unlink(old)
        except OSError:
            pass


def _cleanup_when_done(proc: subprocess.Popen, path: str) -> None:
    try:
        proc.wait()
    except Exception:
        pass
    try:
        os.unlink(path)
    except OSError:
        pass
    with _PLAY_LOCK:
        global _CURRENT_PLAYER, _CURRENT_AUDIO_PATH
        if _CURRENT_PLAYER is proc:
            _CURRENT_PLAYER = None
            _CURRENT_AUDIO_PATH = None

    
def _fallback_save_mp3(path: str) -> Path:
    dest_dir = Path.home() / ".cache" / "street_detection"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "last_tts.mp3"
    shutil.copy2(path, dest)
    return dest


def speak_elevenlabs(
    text: str,
    *,
    api_key: str,
    voice_id: str,
    model_id: str,
    timeout_s: float = 120.0,
    interrupt_previous: bool = False,
) -> None:
    if interrupt_previous:
        stop_current_playback()
    text = truncate_tts_text(text)
    block_playback = os.getenv("ELEVENLABS_BLOCKING_PLAYBACK", "1").strip().lower() not in ("0", "false", "no", "off")
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
    }
    body = {"text": text, "model_id": model_id}
    strict_only = os.getenv("ELEVENLABS_STRICT_ONLY", "1").strip().lower() not in ("0", "false", "no", "off")
    try:
        r = requests.post(url, json=body, headers=headers, timeout=timeout_s)
        r.raise_for_status()
        audio = r.content
        print(f"[ElevenLabs] voice_id={voice_id} model={model_id}")
    except Exception:
        # Optional local fallback for offline use. Strict mode enforces ElevenLabs-only output.
        if (not strict_only) and shutil.which("espeak-ng"):
            print("[ElevenLabs] fallback=espeak-ng")
            subprocess.run(["espeak-ng", "-v", "ar", text], check=False)
            return
        raise RuntimeError("ElevenLabs request failed (strict mode, no local fallback).") from None
    fd, path = tempfile.mkstemp(suffix=".mp3")
    try:
        os.write(fd, audio)
    finally:
        os.close(fd)

    player_cmds: list[list[str]] = [
        ["mpv", "--no-terminal", path],
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
        ["mpg123", "-q", path],
        ["cvlc", "-I", "dummy", "--play-and-exit", path],
    ]
    played = False
    for cmd in player_cmds:
        exe = cmd[0]
        if shutil.which(exe):
            proc = subprocess.Popen(cmd)
            with _PLAY_LOCK:
                global _CURRENT_PLAYER
                global _CURRENT_AUDIO_PATH
                _CURRENT_PLAYER = proc
                _CURRENT_AUDIO_PATH = path
            if block_playback:
                _cleanup_when_done(proc, path)
            else:
                threading.Thread(target=_cleanup_when_done, args=(proc, path), daemon=True).start()
            played = True
            break

    try:
        if not played:
            saved = _fallback_save_mp3(path)
            os.unlink(path)
            print(
                "(No mpv / ffplay / mpg123 / cvlc on PATH. "
                f"Saved MP3 to: {saved}\n"
                "  Install a player, e.g.: sudo apt install mpv   or: sudo apt install mpg123"
            )
    except OSError:
        pass


def speak_from_env(text: str, *, model_id: str | None = None, timeout_s: float = 120.0) -> None:
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    vid = os.environ.get("ELEVENLABS_VOICE_ID", "").strip()
    mid = (model_id or os.environ.get("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5")).strip()
    if not key or not vid:
        raise RuntimeError("ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID must be set for speech.")
    try:
        speak_elevenlabs(text, api_key=key, voice_id=vid, model_id=mid, timeout_s=timeout_s)
    except Exception as e:
        raise RuntimeError(redact_secrets(str(e))) from e