"""
Voice loop: wake phrase → camera frame → Gemini vision → narration (ElevenLabs).
Other utterances → Gemini text Q&A → ElevenLabs (Jordanian Arabic voice from env).

Env (in project .env next to this tree, or export in shell):
  GEMINI_API_KEY
  ELEVENLABS_API_KEY
  ELEVENLABS_VOICE_ID   (your Jordanian Arabic voice)
  ELEVENLABS_MODEL_ID   optional, default eleven_flash_v2_5 (multilingual, low latency)
  WAKE_PHRASES          comma-separated, e.g. "درب,darb,مساعد الملاحة,navigate,detect"

Optional mic mode: pip install SpeechRecognition pyaudio
Screen capture: pip install mss (wake/vision path still uses exactly one Gemini API call per grab)
Playback: install mpv (recommended), ffplay (ffmpeg), mpg123, or VLC (cvlc). If none are found, MP3 is saved under ~/.cache/street_detection/last_tts.mp3.
"""
from __future__ import annotations

import argparse
import os
import contextlib
import time
from pathlib import Path

import cv2
import requests
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ConnectTimeout, ReadTimeout

from .cost_profile import (
    encode_bgr_for_gemini,
    gemini_default_api_width,
    gemini_text_max_output_tokens,
    gemini_temperature,
)
from .elevenlabs_audio import speak_elevenlabs
from .gemini_blind_guide import (
    GEMINI_API_URL,
    _load_dotenv,
    navigation_narration_from_jpeg_bytes,
)
from .redact import redact_secrets


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def _suppress_stderr_fd():
    """Suppress noisy ALSA C-level stderr spam while opening microphones."""
    try:
        saved = os.dup(2)
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), 2)
        yield
    finally:
        try:
            os.dup2(saved, 2)
            os.close(saved)
        except Exception:
            pass


def _vision_narration_with_retries(
    jpeg: bytes,
    *,
    api_key: str,
    model: str,
    min_confidence: float,
    timeout_s: float,
    extra_retries: int,
) -> tuple[str, dict]:
    """One Gemini vision call per attempt; retries only on read/connect timeouts."""
    last_err: BaseException | None = None
    attempts = 1 + max(0, extra_retries)
    for i in range(attempts):
        try:
            return navigation_narration_from_jpeg_bytes(
                jpeg,
                api_key=api_key,
                model=model,
                min_confidence=min_confidence,
                request_timeout=timeout_s,
            )
        except (ReadTimeout, ConnectTimeout, RequestsConnectionError) as e:
            last_err = e
            if i + 1 < attempts:
                print(f"(Gemini vision timed out or network glitch; retry {i + 2}/{attempts} after 1s…)")
                time.sleep(1.0)
            continue
    assert last_err is not None
    raise RuntimeError(
        f"Gemini vision failed after {attempts} attempt(s) ({timeout_s}s timeout each). "
        "Try: --vision-timeout 90 or --api-width 480 (smaller image), or check VPN/firewall."
    ) from last_err


def _gemini_text_answer(
    question: str,
    *,
    api_key: str,
    model: str,
    timeout_s: float,
) -> str:
    system = (
        "أنت مساعد صوتي للمستخدم في الأردن. أجب باختصار بلهجة أردنية طبيعية. "
        "للسؤال عن الطقس: إذا لم يذكر المستخدم مدينة، اسأله أي مدينة يقصد. "
        "لا تخترع إحداثيات GPS أو موقعاً دقيقاً للمستخدم. "
        "للوقت أو الأخبار، يمكنك الإجابة تقريبياً واذكر أن المعلومة قد تتغير."
    )
    url = GEMINI_API_URL.format(model=model)
    payload = {
        "contents": [
            {
                "parts": [{"text": f"{system}\n\nسؤال المستخدم:\n{question.strip()}"}],
            }
        ],
        "generationConfig": {
            "maxOutputTokens": gemini_text_max_output_tokens(),
            "temperature": gemini_temperature(),
        },
    }
    r = requests.post(url, params={"key": api_key}, json=payload, timeout=timeout_s)
    r.raise_for_status()
    data = r.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(str(p.get("text", "")) for p in parts).strip() or "لم أستطع صياغة إجابة."
    except Exception:
        return "لم أستلم نصاً من نموذج المحادثة."


def _wake_phrases_from_env(raw: str) -> list[str]:
    return [p.strip() for p in raw.split(",") if p.strip()]


def _matches_wake(user_text: str, phrases: list[str]) -> bool:
    t = (user_text or "").strip()
    if not t:
        return False
    tl = t.lower()
    for p in phrases:
        p = p.strip()
        if not p:
            continue
        if p in t:
            return True
        pl = p.lower()
        if pl and pl in tl:
            return True
    return False


def _capture_screen_jpeg(width: int) -> bytes:
    """Grab primary monitor once, encode JPEG. Requires ``mss``."""
    try:
        import mss  # type: ignore[import-untyped]
        import numpy as np
    except ImportError as e:
        raise RuntimeError("Screen capture needs: pip install mss numpy") from e
    with mss.mss() as sct:
        mon = sct.monitors[1]
        shot = sct.grab(mon)
        frame = np.array(shot, dtype=np.uint8)[:, :, :3]
    return encode_bgr_for_gemini(frame, max_width=width)


def _capture_jpeg(camera_index: int, width: int) -> bytes:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Empty frame from camera.")
        return encode_bgr_for_gemini(frame, max_width=width)
    finally:
        cap.release()


def _listen_microphone(
    *,
    stt_lang: str,
    timeout_s: float,
    phrase_limit_s: float,
    device_index: int | None = None,
) -> str | None:
    try:
        import speech_recognition as sr  # type: ignore[import-untyped]
    except ImportError as e:
        raise RuntimeError(
            "Mic mode needs: pip install SpeechRecognition pyaudio"
        ) from e
    r = sr.Recognizer()
    # Tunable sensitivity for quiet laptop microphones.
    r.energy_threshold = float(os.environ.get("STT_ENERGY_THRESHOLD", "180"))
    r.dynamic_energy_threshold = os.environ.get("STT_DYNAMIC_ENERGY_THRESHOLD", "1").strip().lower() not in ("0", "false", "no", "off")
    r.dynamic_energy_adjustment_damping = float(os.environ.get("STT_DYNAMIC_DAMPING", "0.15"))
    r.dynamic_energy_ratio = float(os.environ.get("STT_DYNAMIC_RATIO", "1.5"))
    r.pause_threshold = float(os.environ.get("STT_PAUSE_THRESHOLD", "0.8"))
    r.non_speaking_duration = float(os.environ.get("STT_NON_SPEAKING_DURATION", "0.5"))
    chosen_index = device_index
    try:
        with _suppress_stderr_fd():
            names = sr.Microphone.list_microphone_names()
    except Exception:
        names = []
    if chosen_index is not None and names and not (0 <= chosen_index < len(names)):
        print(
            f"[Mic] STT_DEVICE_INDEX={chosen_index} خارج المدى؛ المتاح 0..{len(names) - 1}. سيتم اختيار الافتراضي.",
            flush=True,
        )
        chosen_index = None
    if chosen_index is None:
        # Prefer a real input-capable device, not an output/monitor entry.
        try:
            import pyaudio  # type: ignore[import-untyped]

            with _suppress_stderr_fd():
                pa = pyaudio.PyAudio()
            try:
                try:
                    default_info = pa.get_default_input_device_info()
                    idx = int(default_info.get("index", -1))
                    if idx >= 0:
                        chosen_index = idx
                except Exception:
                    pass
                if chosen_index is None:
                    preferred = ("pulse", "default", "sysdefault", "input", "mic", "microphone")
                    for pref in preferred:
                        for i in range(pa.get_device_count()):
                            info = pa.get_device_info_by_index(i)
                            if int(info.get("maxInputChannels", 0)) <= 0:
                                continue
                            nm = str(info.get("name", ""))
                            if pref in nm.lower():
                                chosen_index = i
                                break
                        if chosen_index is not None:
                            break
                    if chosen_index is None:
                        for i in range(pa.get_device_count()):
                            info = pa.get_device_info_by_index(i)
                            if int(info.get("maxInputChannels", 0)) > 0:
                                chosen_index = i
                                break
            finally:
                pa.terminate()
        except Exception:
            preferred = ("pulse", "default", "sysdefault")
            for pref in preferred:
                for i, nm in enumerate(names):
                    if pref in nm.lower():
                        chosen_index = i
                        break
                if chosen_index is not None:
                    break
    if chosen_index is not None:
        mic_name = names[chosen_index] if 0 <= chosen_index < len(names) else "unknown"
        print(f"[Mic] using device {chosen_index}: {mic_name}", flush=True)
    try:
        with _suppress_stderr_fd():
            with sr.Microphone(device_index=chosen_index) as source:
                r.adjust_for_ambient_noise(source, duration=float(os.environ.get("STT_AMBIENT_CALIBRATION_S", "0.5")))
                try:
                    audio = r.listen(source, timeout=timeout_s, phrase_time_limit=phrase_limit_s)
                except sr.WaitTimeoutError:
                    return None
    except OSError as e:
        names = []
        try:
            names = sr.Microphone.list_microphone_names()
        except Exception:
            pass
        preview = ", ".join(names[:6]) if names else "none detected"
        raise RuntimeError(
            "No usable microphone input found. "
            "Check default input device, then set STT_DEVICE_INDEX (0-based) if needed. "
            f"Detected mics: {preview}. Root cause: {e}"
        ) from e
    langs: list[str] = [stt_lang]
    fallback_raw = os.environ.get("STT_FALLBACK_LANGS", "ar-SA,en-US")
    for x in [s.strip() for s in fallback_raw.split(",") if s.strip()]:
        if x not in langs:
            langs.append(x)
    last_request_error: Exception | None = None
    for lang in langs:
        try:
            return r.recognize_google(audio, language=lang)
        except sr.UnknownValueError:
            continue
        except sr.RequestError as e:
            last_request_error = e
            continue
    if last_request_error is not None:
        raise RuntimeError(f"Speech recognition service error: {last_request_error}") from last_request_error
    return ""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wake phrase → vision navigation TTS; else Gemini Q&A TTS.")
    p.add_argument("--mode", choices=("text", "mic"), default="text", help="Input: typed lines or microphone.")
    p.add_argument(
        "--capture",
        choices=("camera", "screen"),
        default=(os.environ.get("VISION_CAPTURE") or "camera").strip() or "camera",
        help="Where to grab the image for wake/vision: webcam or primary screen (one Gemini call per grab).",
    )
    p.add_argument("--camera", type=int, default=0)
    p.add_argument(
        "--api-width",
        type=int,
        default=gemini_default_api_width(),
        help="Max width before JPEG for vision (env GEMINI_API_WIDTH). 0 = full resolution.",
    )
    p.add_argument("--gemini-model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    p.add_argument("--gemini-timeout", type=float, default=30.0)
    p.add_argument(
        "--vision-timeout",
        type=float,
        default=float(os.environ.get("VISION_GEMINI_TIMEOUT") or "60"),
        help="HTTP read timeout for Gemini vision (image uploads often need 30–90s on slow links).",
    )
    p.add_argument(
        "--vision-retries",
        type=int,
        default=int(os.environ.get("VISION_GEMINI_RETRIES") or "1"),
        help="Extra attempts on timeout/connection errors only (default 1 = up to 2 tries).",
    )
    p.add_argument("--min-confidence", type=float, default=0.35)
    p.add_argument("--eleven-model-id", default=os.environ.get("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5"))
    p.add_argument("--eleven-timeout", type=float, default=120.0)
    p.add_argument("--stt-lang", default=os.environ.get("STT_LANG", "ar-JO"))
    p.add_argument("--stt-device-index", type=int, default=int(os.environ.get("STT_DEVICE_INDEX", "-1")))
    p.add_argument("--listen-timeout", type=float, default=6.0)
    p.add_argument("--phrase-limit", type=float, default=12.0)
    p.add_argument("--no-tts", action="store_true", help="Print text only; do not call ElevenLabs.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _load_dotenv(_project_root() / ".env")

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise RuntimeError("Set GEMINI_API_KEY in .env or environment.")

    eleven_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "").strip()
    if not args.no_tts and (not eleven_key or not voice_id):
        raise RuntimeError("Set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID, or pass --no-tts.")

    wake_raw = os.environ.get("WAKE_PHRASES", "درب,darb,مساعد الملاحة,navigate,detect")
    wake_phrases = _wake_phrases_from_env(wake_raw)
    if not wake_phrases:
        raise RuntimeError("WAKE_PHRASES must contain at least one phrase.")

    print("Wake phrases:", wake_phrases)
    print("Type a line (text mode) or speak after prompt (mic mode). Empty line exits.")
    cap_desc = "screen" if args.capture == "screen" else f"camera {args.camera}"
    print(f"Wake → one {cap_desc} grab + exactly ONE Gemini vision request → narration (TTS).")
    print("Other input → Gemini text Q&A (separate API call) → TTS.")

    while True:
        if args.mode == "text":
            try:
                line = input("\n> ").strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                print()
                break
            if not line:
                break
            heard = line
        else:
            print("(listening…)")
            try:
                heard = _listen_microphone(
                    stt_lang=args.stt_lang,
                    timeout_s=args.listen_timeout,
                    phrase_limit_s=args.phrase_limit,
                    device_index=(None if args.stt_device_index < 0 else args.stt_device_index),
                )
            except RuntimeError as e:
                print(e)
                break
            if heard is None:
                print("(timeout, no speech)")
                continue
            print("Heard:", heard)
            if not heard.strip():
                print("(could not understand audio)")
                continue

        try:
            if _matches_wake(heard, wake_phrases):
                print("Wake detected → capturing image…")
                if args.capture == "screen":
                    jpeg = _capture_screen_jpeg(args.api_width)
                else:
                    jpeg = _capture_jpeg(args.camera, args.api_width)
                # Single Gemini generateContent per successful attempt (retries only on timeout).
                narration, _ = _vision_narration_with_retries(
                    jpeg,
                    api_key=gemini_key,
                    model=args.gemini_model,
                    min_confidence=args.min_confidence,
                    timeout_s=args.vision_timeout,
                    extra_retries=args.vision_retries,
                )
                print("Narration:", narration)
                if not args.no_tts:
                    speak_elevenlabs(
                        narration,
                        api_key=eleven_key,
                        voice_id=voice_id,
                        model_id=args.eleven_model_id,
                        timeout_s=args.eleven_timeout,
                    )
            else:
                answer = _gemini_text_answer(
                    heard,
                    api_key=gemini_key,
                    model=args.gemini_model,
                    timeout_s=args.gemini_timeout,
                )
                print("Answer:", answer)
                if not args.no_tts:
                    speak_elevenlabs(
                        answer,
                        api_key=eleven_key,
                        voice_id=voice_id,
                        model_id=args.eleven_model_id,
                        timeout_s=args.eleven_timeout,
                    )
        except Exception as e:
            print("Error:", redact_secrets(str(e)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
