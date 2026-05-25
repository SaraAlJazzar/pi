"""
درب — مسار كامل: إمّا YOLO26n محلي (شارع/رصيف + عام + درج) أو وضع --gemini-only
(جيميني للرؤية + إليفن لابس للصوت فقط، بدون أوزان محلية).

وجيميني يأخذ صورة كل عدة ثوانٍ ويعطي وصفاً وإرشاداً بالعربية الأردنية.

التشغيل الافتراضي ينتظر كلمة \"درب\" من الميكروفون (--wake-input text للكتابة).
GEMINI_ARABIC=0 يعيد النصوص الإنجليزية (للتجربة فقط).
DARB_GEMINI_ONLY=1 أو --gemini-only يعطّل YOLO المحلي (مناسب لأجهزة ضعيفة أو لتوفير مساحة).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from collections import deque
from pathlib import Path
from types import SimpleNamespace

# Wayland + OpenCV(Qt) can fail to show preview; prefer xcb unless user overrides.
if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import requests

from .audio_cues import play_earcon
from .doctor import check_runtime
from .elevenlabs_audio import speak_elevenlabs, stop_current_playback
from .voice_assistant import _suppress_stderr_fd
from .cost_profile import encode_bgr_for_gemini, gemini_default_api_width
from .gemini_blind_guide import (
    _call_gemini,
    _call_gemini_ocr,
    _decode_objects,
    _draw,
    _frame_quality,
    _gemini_arabic_jordanian,
    _load_dotenv,
    _normalize_command,
    _narrate_environment,
    _ui_command_label,
    _ui_request_state_label,
)
from .live_camera_both import open_capture
from .output_schedule import PriorityOutputBus, navigation_message_priority, run_output_consumer
from .redact import redact_secrets
from .safety_policy import PolicyState, apply_fail_safe, canonicalize_ar, gait_profile, should_speak
from .session_log import SessionLogger

# Default weight paths (mirrors triple_model.py); only used when not --gemini-only.
_DATA_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROAD = _DATA_ROOT / "runs" / "road_sidewalk_yolo26n" / "weights" / "best.pt"
DEFAULT_COCO = _DATA_ROOT / "yolo26n.pt"
DEFAULT_STAIRS = _DATA_ROOT / "runs" / "stairs_yolo26n" / "weights" / "best.pt"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_darb_wake_input() -> str:
    v = (os.environ.get("DARB_WAKE_INPUT") or "mic").strip().lower()
    return v if v in ("text", "mic") else "mic"


def _env_gemini_only() -> bool:
    return os.environ.get("DARB_GEMINI_ONLY", "").strip().lower() in ("1", "true", "yes", "on")


def _default_wake_words() -> list[str]:
    raw = (os.environ.get("DARB_WAKE_WORDS") or "درب,darb").strip()
    words = [w.strip() for w in raw.split(",") if w.strip()]
    defaults = ["درب", "درب درب", "تشغيل", "شغل", "شغّل", "دارب", "ضرب", "darb", "derb", "دربه"]
    out = words or defaults
    for w in defaults:
        if w not in out:
            out.append(w)
    return out


def _default_ocr_wake_words() -> list[str]:
    raw = (os.environ.get("OCR_WAKE_WORDS") or "اقرأ,اقرا,read").strip()
    words = [w.strip() for w in raw.split(",") if w.strip()]
    defaults = ["اقرأ", "اقرا", "اقرالي", "اقرألي", "اقرالي النص", "اقرأ النص", "read"]
    out = words or defaults
    for w in defaults:
        if w not in out:
            out.append(w)
    return out


def _guidance_repeat_key(text: str) -> str:
    """Normalize tiny spelling/diacritic variants so repeated guidance is not spoken again."""
    t = (text or "").strip().lower()
    t = re.sub(r"[\u064b-\u065f\u0670ـ]", "", t)
    t = re.sub(r"[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"[^\w\s\u0600-\u06ff]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _scene_repeat_key(parsed: dict, objects: list) -> str:
    """Coarse scene signature; stable when the image content effectively did not change."""
    env = str(parsed.get("environment", "")).strip().lower()
    safe_path = str(parsed.get("safe_path", "")).strip().lower()
    hazard = str(parsed.get("primary_hazard", "")).strip().lower()
    parts = [env, safe_path, hazard]
    for o in objects[:4]:
        label = getattr(o, "label", "")
        risk = getattr(o, "risk", "")
        pos = getattr(o, "position", "")
        bbox = getattr(o, "bbox", (0, 0, 0, 0))
        coarse_bbox = ",".join(str(round(float(v), 1)) for v in bbox)
        parts.append(f"{label}:{risk}:{pos}:{coarse_bbox}")
    return "|".join(parts)


def _object_area(o: object) -> float:
    bbox = getattr(o, "bbox", (0, 0, 0, 0))
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
    except Exception:
        return 0.0
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _pos_ar(position: str) -> str:
    p = (position or "").strip().lower()
    if p == "left":
        return "على شمالك"
    if p == "right":
        return "على يمينك"
    if p == "center":
        return "قدامك"
    return "قدامك"


def _gemini_voice_instruction(parsed: dict, objects: list, guidance: str, *, ar: bool) -> str:
    """Build ElevenLabs input from Gemini JSON: important label + Gemini walking guidance."""
    g = (guidance or "").strip()
    label = ""
    position = ""
    hazard = str(parsed.get("primary_hazard", "")).strip()
    if hazard and hazard.lower() not in ("none", "n/a", "unknown", "لا يوجد", "بدون", "لا شيء"):
        label = hazard
    if not label and objects:
        top = max(objects, key=_object_area)
        label = str(getattr(top, "label", "")).strip()
        position = str(getattr(top, "position", "")).strip()
    if not label:
        return g
    label_key = _guidance_repeat_key(label)
    guidance_key = _guidance_repeat_key(g)
    if label_key and label_key in guidance_key:
        return g
    if ar:
        where = _pos_ar(position)
        return f"في {label} {where}. {g}" if g else f"في {label} {where}."
    return f"{label} ahead. {g}" if g else f"{label} ahead."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="درب: YOLO ثلاثي اختياري + جيميني دوري (عربي). استخدم --gemini-only بدون أوزان محلية."
    )
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--device-path", type=str, default=None)
    p.add_argument("--now", action="store_true", help="ابدأ فوراً بدون انتظار كلمة درب.")
    p.add_argument(
        "--wake-input",
        choices=("text", "mic"),
        default=_default_darb_wake_input(),
        help='طريقة الالتقاط: mic أو text. يحتاج mic: pip install SpeechRecognition pyaudio. Env: DARB_WAKE_INPUT.',
    )
    p.add_argument(
        "--wake-word",
        action="append",
        default=[],
        help="كلمة تشغيل (كررها لأكثر من كلمة). افتراضي من DARB_WAKE_WORDS مثل: درب,darb",
    )
    p.add_argument(
        "--ocr-wake-word",
        action="append",
        default=[],
        help="كلمة تشغيل لوضع القراءة (OCR) مثل: اقرأ",
    )
    p.add_argument("--ocr-mode", action="store_true", help="ابدأ مباشرة بوضع قراءة النصوص.")
    p.add_argument(
        "--gemini-interval",
        type=float,
        default=float(os.environ.get("DARB_GEMINI_INTERVAL", "3.0")),
        help="ثوانٍ بين طلبات جيميني للرؤية.",
    )
    p.add_argument("--request-timeout", type=float, default=60.0)
    p.add_argument("--gemini-model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite"))
    p.add_argument("--api-width", type=int, default=gemini_default_api_width())
    p.add_argument("--min-confidence", type=float, default=0.35)
    p.add_argument("--min-brightness", type=float, default=float(os.environ.get("MIN_BRIGHTNESS", "28")))
    p.add_argument("--min-sharpness", type=float, default=float(os.environ.get("MIN_SHARPNESS", "28")))
    p.add_argument("--max-stale-seconds", type=float, default=8.0)
    p.add_argument("--command-cooldown", type=float, default=1.0)
    p.add_argument("--road-weights", type=Path, default=DEFAULT_ROAD)
    p.add_argument("--coco-weights", type=Path, default=DEFAULT_COCO)
    p.add_argument("--stairs-weights", type=Path, default=DEFAULT_STAIRS)
    p.add_argument("--conf-road", type=float, default=0.15)
    p.add_argument("--conf-coco", type=float, default=0.25)
    p.add_argument("--conf-stairs", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=int(os.environ.get("YOLO_IMGSZ", "512")))
    p.add_argument(
        "--yolo-every-n",
        type=int,
        default=max(1, int(os.environ.get("YOLO_EVERY_N", "2"))),
        help="Run YOLO every N frames and reuse last detections between runs for lower latency.",
    )
    p.add_argument("--yolo-device", type=str, default="cpu")
    p.add_argument("--speak", action="store_true")
    p.add_argument("--eleven-timeout", type=float, default=120.0)
    p.add_argument("--show", action="store_true", default=True, help="عرض النافذة (افتراضي: مفعّل).")
    p.add_argument("--no-show", action="store_false", dest="show")
    p.add_argument("--half", action="store_true", help="Enable half precision where supported.")
    p.add_argument(
        "--gemini-only",
        action="store_true",
        help="تعطيل YOLO المحلي؛ جيميني + إليفن لابس فقط (يوفّر مساحة). أو DARB_GEMINI_ONLY=1.",
    )
    return p.parse_args()


def _safe_error_message(err: Exception) -> str:
    """Redact API keys and trim noisy transport details."""
    return redact_secrets(str(err))


def _call_gemini_with_retries(
    api_key: str,
    model: str,
    image_bytes: bytes,
    timeout_s: float,
    *,
    ocr_mode: bool = False,
    retries: int | None = None,
) -> dict:
    """
    Retry transient upstream failures (503/timeout), then raise sanitized error.
    """
    last_err: Exception | None = None
    if retries is None:
        retries = int(os.getenv("DARB_GEMINI_RETRIES", "1"))
    for i in range(max(0, retries) + 1):
        try:
            # Gradually increase timeout across retries to survive transient slow upstream responses.
            attempt_timeout_s = timeout_s if i == 0 else min(60.0, timeout_s * (1.0 + 0.5 * i))
            if ocr_mode:
                return _call_gemini_ocr(api_key, model, image_bytes, attempt_timeout_s)
            return _call_gemini(api_key, model, image_bytes, attempt_timeout_s)
        except (requests.Timeout, requests.ConnectionError) as e:
            last_err = e
        except requests.HTTPError as e:
            last_err = e
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code not in (429, 500, 502, 503, 504):
                raise RuntimeError(_safe_error_message(e)) from e
        if i < retries:
            time.sleep(0.8 + 0.6 * i)
    assert last_err is not None
    raise RuntimeError(_safe_error_message(last_err)) from last_err


def _heard_wake_word(text: str, wake_words: list[str]) -> str | None:
    src = text or ""
    low = src.lower()
    norm_src = _guidance_repeat_key(src)
    for w in wake_words:
        ww = w.strip()
        if not ww:
            continue
        norm_w = _guidance_repeat_key(ww)
        if ww in src or ww.lower() in low or (norm_w and norm_w in norm_src):
            return ww
    return None


def wait_for_darb(args: argparse.Namespace) -> bool:
    if args.now:
        return bool(args.ocr_mode)
    ar = _gemini_arabic_jordanian()
    wake_words = args.wake_word if args.wake_word else _default_wake_words()
    ocr_wake_words = args.ocr_wake_word if args.ocr_wake_word else _default_ocr_wake_words()
    emergency_words = [w.strip() for w in (os.getenv("DARB_EMERGENCY_WORDS", "وقف فوري,اسكت,كرر,ساعدني")).split(",") if w.strip()]
    wake_hint = " / ".join(wake_words)
    ocr_hint = " / ".join(ocr_wake_words)
    if args.wake_input == "mic":
        try:
            import pyaudio  # noqa: F401
        except ImportError as e:
            msg = (
                "PyAudio غير مثبت أو فشل بناؤه (يلزم portaudio على النظام).\n"
                "على Ubuntu/Debian نفّذ بالترتيب:\n"
                "  sudo apt update && sudo apt install -y portaudio19-dev\n"
                "  pip install --user pyaudio\n"
                "بديل أحياناً: sudo apt install -y python3-pyaudio\n"
                "ثم أعد تشغيل درب. بدون ميكروفون: --wake-input text"
                if ar
                else "PyAudio missing or failed to build (needs PortAudio headers).\n"
                "Ubuntu/Debian:\n"
                "  sudo apt update && sudo apt install -y portaudio19-dev\n"
                "  pip install --user pyaudio\n"
                "Or try: sudo apt install -y python3-pyaudio\n"
                "Then rerun. No mic: --wake-input text"
            )
            raise RuntimeError(msg) from e
        try:
            import speech_recognition  # noqa: F401
        except ImportError as e:
            msg = (
                "ثبّت: pip install --user SpeechRecognition\n"
                "أو شغّل: python3 -m street_detection.darb_live --wake-input text"
                if ar
                else "Install: pip install --user SpeechRecognition\n"
                "Or: python3 -m street_detection.darb_live --wake-input text"
            )
            raise RuntimeError(msg) from e

    if args.wake_input == "mic":
        if ar:
            print(
                f'قل كلمة التشغيل ({wake_hint}) للبدء أو ({ocr_hint}) لوضع القراءة. (كتابة: --wake-input text | تخطي: --now | إيقاف: Ctrl+C)'
            )
        else:
            print(f'Say ({wake_hint}) to start navigation or ({ocr_hint}) for OCR mode. (--wake-input text | --now | Ctrl+C)')
    elif ar:
        print(f'اكتب ({wake_hint}) للتنقّل أو ({ocr_hint}) للقراءة ثم Enter. أو طوارئ: {" / ".join(emergency_words)}')
    else:
        print(f'Type ({wake_hint}) for navigation or ({ocr_hint}) for OCR mode. (--wake-input mic | --now)')

    if args.wake_input == "text":
        while True:
            try:
                line = input("درب> ").strip() if ar else input("darb> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                raise SystemExit(0)
            m = _heard_wake_word(line, wake_words)
            if m is not None:
                return bool(args.ocr_mode)
            om = _heard_wake_word(line, ocr_wake_words)
            if om is not None:
                return True
            em = _heard_wake_word(line, emergency_words)
            if em is not None:
                print("قف مكانك")
                continue
            if ar:
                print(f"ما وصلتني كلمة تشغيل صحيحة. استخدم ({wake_hint}) أو ({ocr_hint}).")
            else:
                print(f"Expected one wake word from: {wake_hint} or OCR words: {ocr_hint}")
    else:
        from .voice_assistant import _listen_microphone

        stt = os.environ.get("STT_LANG", "ar-JO")
        stt_idx = int(os.environ.get("STT_DEVICE_INDEX", "-1"))
        miss_count = 0
        while True:
            try:
                print("(مستمع…)" if ar else "(listening…)")
                heard = _listen_microphone(
                    stt_lang=stt,
                    timeout_s=10.0,
                    phrase_limit_s=14.0,
                    device_index=(None if stt_idx < 0 else stt_idx),
                )
            except RuntimeError as e:
                print(str(e))
                print("تحويل لوضع الكتابة بسبب مشكلة ميكروفون. اكتب كلمة التشغيل:" if ar else "Switching to text wake due to mic issue.")
                args.wake_input = "text"
                return wait_for_darb(args)
            except KeyboardInterrupt:
                print()
                raise SystemExit(0)
            if heard is None:
                miss_count += 1
                if miss_count % 2 == 0:
                    print("ما سمعت صوت واضح. قرّبي المايك واحكي كلمة التشغيل بوضوح." if ar else "No clear speech heard. Speak wake word clearly near mic.")
                continue
            miss_count = 0
            if not heard.strip():
                print("سمعت صوت بس ما فهمت الكلام. جرّبي مرة ثانية." if ar else "Heard audio but could not recognize speech.")
                continue
            print(heard)
            m = _heard_wake_word(heard, wake_words)
            if m is not None:
                if ar:
                    print("تم — بدء درب.")
                else:
                    print("Starting Darb.")
                return bool(args.ocr_mode)
            om = _heard_wake_word(heard, ocr_wake_words)
            if om is not None:
                if ar:
                    print("تم — بدء وضع القراءة.")
                else:
                    print("Starting OCR mode.")
                return True
            em = _heard_wake_word(heard, emergency_words)
            if em is not None:
                print("قف مكانك")
                continue


def _run_continuous_mic_listener(
    *,
    stop: threading.Event,
    commands: "queue.Queue[str]",
    args: argparse.Namespace,
    ar: bool,
) -> None:
    """Listen in the background while camera is running: اقرأ=OCR, درب=NAV."""
    wake_words = args.wake_word if args.wake_word else _default_wake_words()
    ocr_wake_words = args.ocr_wake_word if args.ocr_wake_word else _default_ocr_wake_words()
    emergency_words = [
        w.strip()
        for w in (os.getenv("DARB_EMERGENCY_WORDS", "وقف فوري,اسكت,كرر,ساعدني")).split(",")
        if w.strip()
    ]
    stt = os.environ.get("STT_LANG", "ar-JO")
    stt_idx = int(os.environ.get("STT_DEVICE_INDEX", "-1"))
    phrase_limit_s = float(os.getenv("DARB_BACKGROUND_MIC_PHRASE_LIMIT_S", "4.0"))
    try:
        import speech_recognition as sr  # type: ignore[import-untyped]
    except Exception as e:
        print(f"[Mic commands] disabled: {e}", flush=True)
        return

    def _choose_input_device() -> int | None:
        if stt_idx >= 0:
            return stt_idx
        try:
            import pyaudio  # type: ignore[import-untyped]

            with _suppress_stderr_fd():
                pa = pyaudio.PyAudio()
            try:
                try:
                    info = pa.get_default_input_device_info()
                    idx = int(info.get("index", -1))
                    if idx >= 0:
                        return idx
                except Exception:
                    pass
                preferred = ("pulse", "default", "sysdefault", "input", "mic", "microphone")
                for pref in preferred:
                    for i in range(pa.get_device_count()):
                        info = pa.get_device_info_by_index(i)
                        if int(info.get("maxInputChannels", 0)) <= 0:
                            continue
                        if pref in str(info.get("name", "")).lower():
                            return i
                for i in range(pa.get_device_count()):
                    info = pa.get_device_info_by_index(i)
                    if int(info.get("maxInputChannels", 0)) > 0:
                        return i
            finally:
                pa.terminate()
        except Exception:
            return None
        return None

    recognizer = sr.Recognizer()
    recognizer.energy_threshold = float(os.environ.get("STT_ENERGY_THRESHOLD", "180"))
    recognizer.dynamic_energy_threshold = os.environ.get("STT_DYNAMIC_ENERGY_THRESHOLD", "1").strip().lower() not in ("0", "false", "no", "off")
    recognizer.dynamic_energy_adjustment_damping = float(os.environ.get("STT_DYNAMIC_DAMPING", "0.15"))
    recognizer.dynamic_energy_ratio = float(os.environ.get("STT_DYNAMIC_RATIO", "1.5"))
    recognizer.pause_threshold = float(os.environ.get("STT_PAUSE_THRESHOLD", "0.7"))
    recognizer.non_speaking_duration = float(os.environ.get("STT_NON_SPEAKING_DURATION", "0.4"))
    langs: list[str] = [stt]
    for x in [s.strip() for s in os.getenv("STT_FALLBACK_LANGS", "ar-JO,ar-SA,en-US").split(",") if s.strip()]:
        if x not in langs:
            langs.append(x)

    def _handle_heard(heard: str) -> None:
        if not heard:
            return
        print(f"[Mic heard] {heard}", flush=True)
        if _heard_wake_word(heard, ocr_wake_words):
            print("[Mic command] OCR", flush=True)
            commands.put("OCR")
        elif _heard_wake_word(heard, wake_words):
            print("[Mic command] NAV", flush=True)
            commands.put("NAV")
        elif _heard_wake_word(heard, emergency_words):
            print("[Mic command] STOP", flush=True)
            commands.put("STOP")

    def _callback(_recognizer: object, audio: object) -> None:
        if stop.is_set():
            return
        for lang in langs:
            try:
                heard = recognizer.recognize_google(audio, language=lang).strip()
                if heard:
                    _handle_heard(heard)
                    return
            except sr.UnknownValueError:
                continue
            except sr.RequestError as e:
                print(f"[Mic command STT error] {e}", flush=True)
                return
        print("[Mic command miss] ما فهمت أمر واضح" if ar else "[Mic command miss] no clear command", flush=True)

    try:
        with _suppress_stderr_fd():
            chosen_device = _choose_input_device()
            if chosen_device is not None:
                try:
                    names = sr.Microphone.list_microphone_names()
                    mic_name = names[chosen_device] if 0 <= chosen_device < len(names) else "unknown"
                except Exception:
                    mic_name = "unknown"
                print(f"[Mic commands] using device {chosen_device}: {mic_name}", flush=True)
            source = sr.Microphone(device_index=chosen_device)
            # Calibrate briefly using a temporary open; listen_in_background will open it again.
            with source as calibration_source:
                recognizer.adjust_for_ambient_noise(
                    calibration_source,
                    duration=float(os.environ.get("STT_AMBIENT_CALIBRATION_S", "0.5")),
                )
            stopper = recognizer.listen_in_background(
                source,
                _callback,
                phrase_time_limit=phrase_limit_s,
            )
        print("[Mic commands] شغّال بالخلفية: قول اقرأ للقراءة، درب للملاحة" if ar else "[Mic commands] background active: say read for OCR, darb for navigation", flush=True)
        while not stop.is_set():
            time.sleep(0.2)
        stopper(wait_for_stop=False)
    except Exception as e:
        print(f"[Mic commands] stopped: {e}", flush=True)
        return


def _run_continuous_mic_listener_old(
    *,
    stop: threading.Event,
    commands: "queue.Queue[str]",
    args: argparse.Namespace,
    ar: bool,
) -> None:
    """Legacy polling listener kept as fallback for debugging."""
    try:
        from .voice_assistant import _listen_microphone
    except Exception as e:
        print(f"[Mic commands] disabled: {e}", flush=True)
        return

    wake_words = args.wake_word if args.wake_word else _default_wake_words()
    ocr_wake_words = args.ocr_wake_word if args.ocr_wake_word else _default_ocr_wake_words()
    emergency_words = [
        w.strip()
        for w in (os.getenv("DARB_EMERGENCY_WORDS", "وقف فوري,اسكت,كرر,ساعدني")).split(",")
        if w.strip()
    ]
    stt = os.environ.get("STT_LANG", "ar-JO")
    stt_idx = int(os.environ.get("STT_DEVICE_INDEX", "-1"))
    timeout_s = float(os.getenv("DARB_BACKGROUND_MIC_TIMEOUT_S", "5.0"))
    phrase_limit_s = float(os.getenv("DARB_BACKGROUND_MIC_PHRASE_LIMIT_S", "4.0"))
    print("[Mic commands legacy] شغّال: قول اقرأ للقراءة، درب للملاحة" if ar else "[Mic commands legacy] active", flush=True)
    miss_count = 0
    while not stop.is_set():
        try:
            heard = _listen_microphone(
                stt_lang=stt,
                timeout_s=timeout_s,
                phrase_limit_s=phrase_limit_s,
                device_index=(None if stt_idx < 0 else stt_idx),
            )
        except RuntimeError as e:
            print(f"[Mic commands] stopped: {e}", flush=True)
            return
        except Exception:
            time.sleep(0.2)
            continue
        if stop.is_set() or not heard:
            miss_count += 1
            if miss_count % 3 == 0:
                print("[Mic command miss] ما فهمت أمر واضح" if ar else "[Mic command miss] no clear command", flush=True)
            continue
        miss_count = 0
        print(f"[Mic heard] {heard}", flush=True)
        if _heard_wake_word(heard, ocr_wake_words):
            print("[Mic command] OCR", flush=True)
            commands.put("OCR")
        elif _heard_wake_word(heard, wake_words):
            print("[Mic command] NAV", flush=True)
            commands.put("NAV")
        elif _heard_wake_word(heard, emergency_words):
            print("[Mic command] STOP", flush=True)
            commands.put("STOP")


def run_darb_loop(args: argparse.Namespace, api_key: str, *, ocr_mode: bool = False) -> None:
    ar = _gemini_arabic_jordanian()
    session = SessionLogger("darb")
    session.write(
        "start",
        ocr_mode=ocr_mode,
        gemini_only=args.gemini_only,
        runtime=check_runtime(),
        gait=gait_profile(),
        ethical_notice=True,
    )
    print("تنبيه: هذا النظام مساعد فقط ولا يغني عن العصا/كلب الإرشاد." if ar else "Safety notice: assistive only; not a replacement for cane/guide dog.")
    print("خلّي الكاميرا بمستوى الصدر وموجهة لقدّام." if ar else "Keep camera chest-level, facing forward.")
    if args.gemini_only:
        road_m = coco_m = stairs_m = None
        _draw_cv2_boxes = None  # type: ignore[assignment]
    else:
        from .triple_model import _draw_cv2_boxes, _load_models

        yolo_ns = SimpleNamespace(
            road_weights=args.road_weights,
            coco_weights=args.coco_weights,
            stairs_weights=args.stairs_weights,
        )
        road_m, coco_m, stairs_m = _load_models(yolo_ns)
    cap = open_capture(args.camera, args.device_path)
    if not cap.isOpened():
        raise RuntimeError("تعذّر فتح الكاميرا." if ar else "Cannot open camera.")

    last_call = 0.0
    cached_objects = []
    cached_guidance = "جاري تحليل الصورة…" if ar else "Starting analysis..."
    cached_narration = (
        "المشهد غير معروف. معوقات الحركة غير معروفة. طريقة المشي: ثبت مكانك."
        if ar
        else "Environment unknown. Movement blockers unknown. How to walk: hold position."
    )
    cached_command = "SCAN"
    request_state = "idle"
    req_future: Future | None = None
    executor = ThreadPoolExecutor(max_workers=1)
    last_update_ts = 0.0
    last_gemini_text_ts = 0.0
    last_command_change_ts = 0.0
    cached_parsed: dict = {}
    last_output_sig: tuple[int, str] | None = None
    last_scene_sig = ""
    last_gemini_text = ""
    infer_task_id = 0
    live_task_id = 0
    # Frame buffer size = 1 (latest frame only).
    latest_frame: deque = deque(maxlen=1)
    frame_stop = threading.Event()
    mic_command_stop = threading.Event()
    mic_commands: queue.Queue[str] = queue.Queue()
    mic_thread: threading.Thread | None = None
    repeat_cooldown_s = float(os.getenv("GUIDANCE_REPEAT_COOLDOWN_S", "4.0"))
    same_scene_suppress_s = float(os.getenv("GUIDANCE_SAME_SCENE_SUPPRESS_S", "30.0"))
    last_spoken_text = ""
    last_spoken_repeat_key = ""
    last_spoken_scene_key = ""
    last_spoken_scene_ts = 0.0
    last_spoken_ts = 0.0
    policy = PolicyState()
    fps_clock = time.time()
    frames = 0
    api_last_latency_ms = 0.0
    frame_idx = 0
    last_r_road = None
    last_r_coco = None
    last_r_stairs = None
    req_started_ts = 0.0
    infer_max_s_env = float(os.getenv("DARB_INFER_MAX_S", "10.0"))
    # Avoid canceling Gemini before its own HTTP timeout finishes.
    infer_max_s = max(infer_max_s_env, float(args.request_timeout) + 2.0)
    stale_grace_s = float(os.getenv("DARB_STALE_GRACE_S", "3.0"))
    start_ts = time.time()

    continuous_mic = os.getenv("DARB_CONTINUOUS_MIC", "1").strip().lower() not in ("0", "false", "no", "off")
    if continuous_mic:
        mic_thread = threading.Thread(
            target=_run_continuous_mic_listener,
            kwargs={"stop": mic_command_stop, "commands": mic_commands, "args": args, "ar": ar},
            daemon=True,
        )
        mic_thread.start()

    output_bus = PriorityOutputBus()
    output_stop = threading.Event()
    speak_fn = None
    if args.speak:
        ekey = os.getenv("ELEVENLABS_API_KEY", "").strip()
        evid = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
        emid = os.getenv("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5").strip()
        eto = float(args.eleven_timeout)
        if ekey and evid:

            def _speak(m: str, _k: str = ekey, _v: str = evid, _mid: str = emid, _t: float = eto) -> None:
                speak_elevenlabs(m, api_key=_k, voice_id=_v, model_id=_mid, timeout_s=_t, interrupt_previous=False)

            speak_fn = _speak
    out_thread = threading.Thread(
        target=run_output_consumer,
        kwargs={"bus": output_bus, "stop": output_stop, "speak": speak_fn, "poll_s": 0.2, "label": "darb"},
        daemon=True,
    )
    out_thread.start()

    mode_label = "OCR" if ocr_mode else "NAV"
    if ar:
        if args.gemini_only:
            print(
                "درب يعمل:",
                mode_label,
                "| وضع جيميني فقط (بدون YOLO محلي) + جيميني كل",
                args.gemini_interval,
                "ثانية. q للخروج.",
            )
        else:
            print(
                "درب يعمل:",
                mode_label,
                "| YOLO ثلاثي كل إطار + جيميني كل",
                args.gemini_interval,
                "ثانية. q للخروج.",
            )
    elif args.gemini_only:
        print(
            "Darb live:",
            mode_label,
            "| Gemini-only (no local YOLO) + Gemini every",
            args.gemini_interval,
            "s. Press q.",
        )
    else:
        print("Darb live: triple YOLO + Gemini every", args.gemini_interval, "s. Press q.")

    window_ok = True
    if args.show:
        try:
            cv2.namedWindow("درب" if ar else "Darb", cv2.WINDOW_NORMAL)
        except cv2.error as e:
            window_ok = False
            print(
                ("تعذّر فتح نافذة الكاميرا. شغّل على X11 أو نفّذ: QT_QPA_PLATFORM=xcb ...\n" f"{e}")
                if ar
                else ("Failed to create camera window. Use X11 or run with QT_QPA_PLATFORM=xcb.\n" f"{e}")
            )
    def _capture_loop() -> None:
        while not frame_stop.is_set():
            ok, fr = cap.read()
            if not ok:
                continue
            latest_frame.append(fr)

    cap_thread = threading.Thread(target=_capture_loop, daemon=True)
    cap_thread.start()
    try:
        while True:
            if not latest_frame:
                time.sleep(0.005)
                continue
            frame = latest_frame[-1]
            now = time.time()
            frame_idx += 1
            while True:
                try:
                    mic_cmd = mic_commands.get_nowait()
                except queue.Empty:
                    break
                if mic_cmd == "OCR" and not ocr_mode:
                    ocr_mode = True
                    if req_future is not None:
                        req_future.cancel()
                        req_future = None
                    last_call = 0.0
                    last_output_sig = None
                    last_scene_sig = ""
                    last_gemini_text = ""
                    cached_parsed = {}
                    cached_objects = []
                    cached_guidance = "وضع القراءة شغّال. وجّه النص قدام الكاميرا." if ar else "OCR mode active. Point text at the camera."
                    request_state = "idle"
                    print("[Mode] OCR", flush=True)
                    output_bus.replace_with(1, cached_guidance)
                elif mic_cmd == "NAV" and ocr_mode:
                    ocr_mode = False
                    if req_future is not None:
                        req_future.cancel()
                        req_future = None
                    last_call = 0.0
                    last_output_sig = None
                    last_scene_sig = ""
                    last_gemini_text = ""
                    cached_parsed = {}
                    cached_objects = []
                    cached_guidance = "رجعنا لوضع الملاحة." if ar else "Navigation mode active."
                    request_state = "idle"
                    print("[Mode] NAV", flush=True)
                    output_bus.replace_with(1, cached_guidance)
                elif mic_cmd == "STOP":
                    cached_guidance = "قف مكانك" if ar else "Stop"
                    cached_command = "STOP"
                    request_state = "stale"
                    print("[Mode command] STOP", flush=True)
                    output_bus.replace_with(0, cached_guidance)

            if args.gemini_only:
                vis = frame.copy()
            else:
                assert _draw_cv2_boxes is not None and road_m is not None and coco_m is not None and stairs_m is not None
                run_yolo_now = (frame_idx % max(1, args.yolo_every_n) == 1) or last_r_road is None
                if run_yolo_now:
                    r_road = road_m.predict(
                        source=frame,
                        conf=args.conf_road,
                        imgsz=args.imgsz,
                        device=args.yolo_device,
                        verbose=False,
                        half=args.half,
                    )[0]
                    r_coco = coco_m.predict(
                        source=frame,
                        conf=args.conf_coco,
                        imgsz=args.imgsz,
                        device=args.yolo_device,
                        verbose=False,
                        half=args.half,
                    )[0]
                    r_stairs = stairs_m.predict(
                        source=frame,
                        conf=args.conf_stairs,
                        imgsz=args.imgsz,
                        device=args.yolo_device,
                        verbose=False,
                        half=args.half,
                    )[0]
                    last_r_road, last_r_coco, last_r_stairs = r_road, r_coco, r_stairs
                else:
                    r_road, r_coco, r_stairs = last_r_road, last_r_coco, last_r_stairs

                vis = frame.copy()
                _draw_cv2_boxes(vis, r_road, (0, 180, 0), "ش")
                _draw_cv2_boxes(vis, r_coco, (30, 144, 255), "ك")
                _draw_cv2_boxes(vis, r_stairs, (220, 20, 60), "د")

            if req_future is not None and req_future.done():
                try:
                    t0 = time.time()
                    task_id, parsed = req_future.result()
                    if task_id != live_task_id:
                        req_future = None
                        continue
                    api_last_latency_ms = (time.time() - t0) * 1000.0
                    cached_parsed = parsed
                    print("[Gemini JSON]", json.dumps(parsed, ensure_ascii=False), flush=True)
                    cached_objects, cached_guidance = _decode_objects(
                        parsed, min_conf=args.min_confidence
                    )
                    # ElevenLabs input comes from Gemini JSON: detected label + walking instruction.
                    raw_gemini_guidance = str(parsed.get("guidance", "")).strip()
                    last_gemini_text = _gemini_voice_instruction(
                        parsed,
                        cached_objects,
                        raw_gemini_guidance or cached_guidance,
                        ar=ar,
                    )
                    if last_gemini_text:
                        last_gemini_text_ts = now
                    if raw_gemini_guidance:
                        print("[Gemini guidance]", raw_gemini_guidance, flush=True)
                    if last_gemini_text and last_gemini_text != raw_gemini_guidance:
                        print("[Gemini voice]", last_gemini_text, flush=True)
                    if ocr_mode:
                        rt = str(parsed.get("readable_text", "")).strip()
                        if rt and rt.lower() not in ("none", "n/a", "unknown", "لا يوجد", "ما في", "لا شيء"):
                            cached_guidance = f"النص المقروء: {rt[:240]}"
                            last_gemini_text = rt[:240]
                            last_gemini_text_ts = now
                        else:
                            cached_guidance = "ما في نص واضح للقراءة. قرّب الورقة وخليها بنص الكاميرا."
                    cached_narration = _narrate_environment(parsed, cached_objects, cached_guidance)
                    next_cmd = _normalize_command(cached_guidance)
                    if next_cmd != cached_command and (now - last_command_change_ts) >= args.command_cooldown:
                        cached_command = next_cmd
                        last_command_change_ts = now
                    request_state = "updated"
                    last_update_ts = now
                    play_earcon("analyzing")
                except Exception as e:
                    cached_parsed = {}
                    cached_guidance = (f"خطأ جيميني: {e}" if ar else f"Gemini error: {e}")
                    print("[Gemini ERROR]", cached_guidance, flush=True)
                    last_gemini_text = ""
                    cached_narration = (
                        f"المشهد غير معروف. معوقات الحركة غير معروفة. طريقة المشي: {cached_guidance}"
                        if ar
                        else f"Environment unknown. Movement blockers unknown. How to walk: {cached_guidance}"
                    )
                    cached_command = "STOP"
                    request_state = "error"
                    play_earcon("danger")
                req_future = None
            elif req_future is not None and (now - req_started_ts) > infer_max_s:
                # Cancel stuck inference and continue with a fresh frame.
                req_future.cancel()
                req_future = None
                request_state = "stale"
                cached_guidance = "وقف مكانك" if ar else "Hold position"
                cached_narration = cached_guidance
                print(
                    f"[Gemini TIMEOUT] request exceeded infer_max_s={infer_max_s:.1f}s (request-timeout={args.request_timeout:.1f}s)",
                    flush=True,
                )

            if req_future is None and (now - last_call >= args.gemini_interval):
                brightness, sharpness = _frame_quality(frame)
                allow_lowq = os.getenv("ALLOW_GEMINI_ON_LOW_QUALITY", "1").strip().lower() not in ("0", "false", "no")
                if brightness < args.min_brightness:
                    cached_guidance = (
                        "إضاءة ضعيفة. ثبت مكانك ووجّه الكاميرا نحو إضاءة أوضح."
                        if ar
                        else "Low light. Hold position and point camera toward brighter path."
                    )
                    cached_narration = (
                        f"المشهد غير واضح (إضاءة ضعيفة). معوقات الحركة غير معروفة. طريقة المشي: {cached_guidance}"
                        if ar
                        else f"Environment unclear (low light). Movement blockers unknown. How to walk: {cached_guidance}"
                    )
                    cached_command = "STOP"
                    request_state = "low-light"
                    last_call = now
                    play_earcon("low-light")
                    if allow_lowq:
                        jpg_bytes = encode_bgr_for_gemini(frame, max_width=args.api_width)
                        infer_task_id += 1
                        live_task_id = infer_task_id

                        def _infer(_tid: int, _jpg: bytes):
                            return _tid, _call_gemini_with_retries(
                                api_key,
                                args.gemini_model,
                                _jpg,
                                args.request_timeout,
                                ocr_mode=ocr_mode,
                            )

                        req_future = executor.submit(_infer, live_task_id, jpg_bytes)
                        req_started_ts = now
                        request_state = "analyzing"
                        print(f"[Gemini request] id={live_task_id} state=analyzing (low-light)", flush=True)
                elif sharpness < args.min_sharpness:
                    cached_guidance = (
                        "الصورة مش واضحة. اثبت مكانك وبطّئ حركة راسك."
                        if ar
                        else "Image is blurry. Hold position and stabilize your head."
                    )
                    cached_narration = (
                        f"المشهد غير واضح (ضبابية). معوقات الحركة غير معروفة. طريقة المشي: {cached_guidance}"
                        if ar
                        else f"Environment unclear (blur). Movement blockers unknown. How to walk: {cached_guidance}"
                    )
                    cached_command = "STOP"
                    request_state = "blurry"
                    last_call = now
                    play_earcon("danger")
                    if allow_lowq:
                        jpg_bytes = encode_bgr_for_gemini(frame, max_width=args.api_width)
                        infer_task_id += 1
                        live_task_id = infer_task_id

                        def _infer(_tid: int, _jpg: bytes):
                            return _tid, _call_gemini_with_retries(
                                api_key,
                                args.gemini_model,
                                _jpg,
                                args.request_timeout,
                                ocr_mode=ocr_mode,
                            )

                        req_future = executor.submit(_infer, live_task_id, jpg_bytes)
                        req_started_ts = now
                        request_state = "analyzing"
                        print(f"[Gemini request] id={live_task_id} state=analyzing (blurry)", flush=True)
                else:
                    jpg_bytes = encode_bgr_for_gemini(frame, max_width=args.api_width)
                    infer_task_id += 1
                    live_task_id = infer_task_id
                    if req_future is not None:
                        req_future.cancel()

                    def _infer(_tid: int, _jpg: bytes):
                        return _tid, _call_gemini_with_retries(
                            api_key,
                            args.gemini_model,
                            _jpg,
                            args.request_timeout,
                            ocr_mode=ocr_mode,
                        )

                    req_future = executor.submit(
                        _infer,
                        live_task_id,
                        jpg_bytes,
                    )
                    last_call = now
                    req_started_ts = now
                    request_state = "analyzing"
                    print(f"[Gemini request] id={live_task_id} state=analyzing", flush=True)

            if (
                last_update_ts > 0
                and (now - last_update_ts) > args.max_stale_seconds
                and (now - start_ts) > stale_grace_s
            ):
                cached_guidance = (
                    "التحليل قديم. ثبت مكانك ولف راسك ببطء يمين ويسار."
                    if ar
                    else "Perception is stale. Hold position and scan slowly left and right."
                )
                cached_narration = (
                    f"التحليل قديم. معوقات الحركة غير مؤكدة. طريقة المشي: {cached_guidance}"
                    if ar
                    else f"Environment stale. Movement blockers unknown. How to walk: {cached_guidance}"
                )
                cached_command = "STOP"
                request_state = "stale"
                last_gemini_text = ""
                play_earcon("stale")

            original_guidance = cached_guidance
            conflicting = ("يسار" in cached_guidance and "يمين" in cached_guidance) or (
                "left" in cached_guidance.lower() and "right" in cached_guidance.lower()
            )
            gtxt = (cached_guidance or "").strip().lower()
            has_action_text = bool(gtxt) and not any(
                x in gtxt
                for x in (
                    "خطأ جيميني",
                    "gemini error",
                    "ما رجّعش",
                    "no structured response",
                    "could not parse",
                    "starting analysis",
                    "جاري تحليل",
                )
            )
            # In text-only Gemini mode, objects may be empty even with valid guidance text.
            # Do not trigger low-confidence fail-safe while request is still in-flight.
            low_conf = (len(cached_objects) == 0 and request_state == "updated" and not has_action_text)
            # Treat stale as fail-safe only when no request is currently running.
            stale = (request_state in ("stale", "error", "low-light", "blurry")) and (req_future is None)
            cached_guidance = apply_fail_safe(cached_guidance, stale=stale, low_conf=low_conf, conflicting=conflicting)

            pri = navigation_message_priority(
                parsed=cached_parsed,
                objects=cached_objects,
                guidance=cached_guidance,
                command=cached_command,
                request_state=request_state,
            )
            # Keep Gemini's own wording unless fail-safe explicitly overrode it.
            if ar and cached_guidance != original_guidance:
                cached_guidance = canonicalize_ar(cached_guidance, cached_command)
            # ElevenLabs input should be Gemini response text whenever available.
            if last_gemini_text:
                cached_narration = last_gemini_text
            else:
                cached_narration = _narrate_environment(cached_parsed, cached_objects, cached_guidance)
            sig = (pri, cached_narration)
            should_emit = False
            if should_speak(cached_command, pri, now, policy, float(args.command_cooldown)):
                should_emit = True
            # Also emit when Gemini produced new wording, even if command class is unchanged.
            if (last_gemini_text or "").strip() and (last_gemini_text.strip() != last_spoken_text):
                should_emit = True
            if last_output_sig != sig and should_emit:
                last_output_sig = sig
                scene_sig = "|".join(
                    [
                        request_state,
                        cached_command,
                        cached_guidance[:180],
                        ",".join([o.label for o in cached_objects[:3]]),
                    ]
                )
                # Speak only fresh Gemini response text when available.
                g = (last_gemini_text or "").strip()
                if any(k in g for k in ("سيارة", "car", "درج", "stairs", "عائق", "obstacle")):
                    pri = 0
                # If Gemini text is not ready yet, keep silent for TTS (avoid wasting credits
                # on "analyzing..." status) and wait for actual guidance text.
                spoken = g
                if not spoken:
                    recent_gemini = (now - last_gemini_text_ts) < 6.0
                    if recent_gemini:
                        spoken = (last_gemini_text or "").strip()
                    if not spoken and request_state == "analyzing":
                        spoken = ""
                    elif not spoken and request_state in ("error", "stale", "low-light", "blurry"):
                        spoken = spoken or (cached_guidance or "").strip()
                if spoken == last_spoken_text and (now - last_spoken_ts) < repeat_cooldown_s:
                    spoken = ""
                if spoken:
                    spoken_repeat_key = _guidance_repeat_key(spoken)
                    current_scene_key = _scene_repeat_key(cached_parsed, cached_objects)
                    same_scene = current_scene_key == last_spoken_scene_key
                    same_guidance = spoken_repeat_key == last_spoken_repeat_key
                    suppress_same_scene = (
                        same_scene
                        and same_guidance
                        and (now - last_spoken_scene_ts) < same_scene_suppress_s
                        and pri > 0
                    )
                    if suppress_same_scene:
                        print("[TTS skip] same scene and same guidance", flush=True)
                        spoken = ""
                if scene_sig != last_scene_sig:
                    output_bus.replace_with(pri, spoken)
                    last_scene_sig = scene_sig
                else:
                    output_bus.publish(pri, spoken)
                policy.last_spoken_ts = now
                policy.last_command = cached_command
                policy.last_priority = pri
                if spoken:
                    last_spoken_text = spoken
                    last_spoken_repeat_key = _guidance_repeat_key(spoken)
                    last_spoken_scene_key = _scene_repeat_key(cached_parsed, cached_objects)
                    last_spoken_scene_ts = now
                    last_spoken_ts = now
                    session.write("msg", data=json.dumps({"priority": pri, "command": cached_command, "speak": spoken}, ensure_ascii=False))

            vis = _draw(vis, cached_objects, cached_guidance)
            frames += 1
            if now - fps_clock >= 1.0:
                fps = frames / max(0.001, (now - fps_clock))
                fps_clock = now
                frames = 0
                min_fps = float(os.getenv("DARB_MIN_FPS", "2.5"))
                if fps < min_fps:
                    # Do not override fresh Gemini guidance just because render FPS dipped briefly.
                    freshness_s = now - last_update_ts if last_update_ts > 0 else 999.0
                    stale_for_fps = freshness_s > max(4.0, float(args.gemini_interval) * 2.0)
                    if stale_for_fps and req_future is None:
                        request_state = "stale"
                        cached_guidance = "وقف مكانك"
                imu_stability = float(os.getenv("PHONE_IMU_STABILITY", "1.0"))
                gps_speed = float(os.getenv("PHONE_GPS_SPEED_MPS", "0.0"))
                if imu_stability < 0.35:
                    cached_guidance = "وقف مكانك"
                    request_state = "stale"
                session.write(
                    "health",
                    fps=fps,
                    api_latency_ms=api_last_latency_ms,
                    queue=output_bus.pending_count(),
                    state=request_state,
                    imu_stability=imu_stability,
                    gps_speed_mps=gps_speed,
                )
            qn = output_bus.pending_count()
            st_lbl = _ui_request_state_label(request_state)
            cmd_lbl = _ui_command_label(cached_command)
            if ar:
                gem_line = f"جيميني: {st_lbl}"
                cmd_line = f"أمر: {cmd_lbl}"
                q_line = f"طابور: {qn} (أولوية {pri})"
                y_line = "جيميني فقط (بدون YOLO)" if args.gemini_only else "YOLO: شارع + عام + درج"
                mode_line = f"الوضع: {'قراءة نص' if ocr_mode else 'ملاحة'}"
            else:
                gem_line = f"Gemini: {request_state}"
                cmd_line = f"Command: {cached_command}"
                q_line = f"OutQ: {qn} (pri {pri})"
                y_line = "Gemini-only (no local YOLO)" if args.gemini_only else "YOLO: road + coco + stairs"
                mode_line = f"Mode: {'OCR' if ocr_mode else 'NAV'}"
            cv2.putText(vis, gem_line, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, cmd_line, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, q_line, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 2, cv2.LINE_AA)
            cv2.putText(vis, y_line, (10, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, mode_line, (10, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 180), 2, cv2.LINE_AA)
            cv2.putText(vis, f"API ms: {int(api_last_latency_ms)}", (10, 164), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 180), 2, cv2.LINE_AA)

            if args.show and window_ok:
                cv2.imshow("درب" if ar else "Darb", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        mic_command_stop.set()
        frame_stop.set()
        cap_thread.join(timeout=1.5)
        if mic_thread is not None:
            mic_thread.join(timeout=1.0)
        if req_future is not None:
            req_future.cancel()
        stop_current_playback()
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except KeyboardInterrupt:
            executor.shutdown(wait=False, cancel_futures=True)
        output_stop.set()
        out_thread.join(timeout=4.0)
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
        session.write("stop")


def main() -> None:
    args = parse_args()
    _load_dotenv(_project_root() / ".env")
    if _env_gemini_only():
        args.gemini_only = True
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ضع GEMINI_API_KEY في .env" if _gemini_arabic_jordanian() else "Set GEMINI_API_KEY in .env")
    start_ocr = wait_for_darb(args)
    run_darb_loop(args, api_key, ocr_mode=start_ocr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nتم الإيقاف." if _gemini_arabic_jordanian() else "\nInterrupted.")
