"""
Priority-ordered output for live navigation: dangerous / safety messages first.

Used while Gemini vision runs asynchronously: publish narration to a bus; a
consumer thread prints and optionally speaks items in priority order (0 first).
"""
from __future__ import annotations

import heapq
import os
import threading
import time
from typing import Any, Callable

from .audio_cues import play_earcon
from .cost_profile import elevenlabs_speak_max_priority


def _arabic_console() -> bool:
    return os.getenv("GEMINI_ARABIC", "1").strip().lower() not in ("0", "false", "no", "off")


# Lower number = higher priority (processed first).
CRITICAL = 0
WARN = 1
INFO = 2


def navigation_message_priority(
    *,
    parsed: dict[str, Any],
    objects: list[Any],
    guidance: str,
    command: str,
    request_state: str,
) -> int:
    """Classify narration for scheduling: critical hazards and sensor fallbacks first."""
    rs = (request_state or "").lower().strip()
    if rs in ("error", "low-light", "blurry", "stale"):
        return CRITICAL
    cmd = (command or "").upper().strip()
    if cmd == "STOP":
        return CRITICAL
    g = (guidance or "").lower()
    if "stop" in g or "hold position" in g:
        return CRITICAL
    g_raw = guidance or ""
    for tok in ("قف", "توقف", "لا تتحرك", "ثبت مكانك", "لا تكمل للأمام", "خطر مباشر"):
        if tok in g_raw:
            return CRITICAL

    def _cx(o: Any) -> float:
        x1, _, x2, _ = o.bbox
        return (x1 + x2) / 2.0

    for o in objects:
        if getattr(o, "risk", "low") != "high":
            continue
        cx = _cx(o)
        if 0.28 <= cx <= 0.72:
            return CRITICAL
    for o in objects:
        if getattr(o, "risk", "low") == "medium" and 0.28 <= _cx(o) <= 0.72:
            return WARN

    ph = str(parsed.get("primary_hazard", "")).strip().lower()
    if ph and ph not in ("none", "n/a", "unknown", "لا يوجد", "بدون", "لا شيء", ""):
        return WARN
    for o in objects:
        if getattr(o, "risk", "low") == "high":
            return WARN
    if cmd in ("LEFT", "RIGHT"):
        return WARN
    return INFO


class PriorityOutputBus:
    """
    Min-heap on (priority, seq, text). On CRITICAL publish, drop queued WARN/INFO
    so outdated mild guidance is not spoken after an alert.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._heap: list[tuple[int, int, str]] = []
        self._seq = 0

    def publish(self, priority: int, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self._cv:
            if priority == CRITICAL:
                self._heap = [x for x in self._heap if x[0] == CRITICAL]
                heapq.heapify(self._heap)
            elif priority == WARN:
                self._heap = [x for x in self._heap if x[0] <= WARN]
                heapq.heapify(self._heap)
            self._seq += 1
            heapq.heappush(self._heap, (priority, self._seq, text))
            self._cv.notify()

    def replace_with(self, priority: int, text: str) -> None:
        """Drop queued items and keep only the latest scene message."""
        text = (text or "").strip()
        if not text:
            return
        with self._cv:
            self._heap = []
            self._seq += 1
            heapq.heappush(self._heap, (priority, self._seq, text))
            self._cv.notify()

    def wait_next(self, timeout: float | None) -> tuple[int, str] | None:
        with self._cv:
            if timeout is None:
                while not self._heap:
                    self._cv.wait()
            else:
                end = time.monotonic() + timeout
                while not self._heap:
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cv.wait(timeout=remaining)
            pri, _, text = heapq.heappop(self._heap)
            return (pri, text)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._heap)


def run_output_consumer(
    bus: PriorityOutputBus,
    stop: threading.Event,
    *,
    speak: Callable[[str], None] | None = None,
    poll_s: float = 0.2,
    label: str = "nav",
) -> None:
    """Blocking loop: ordered print + optional TTS until ``stop`` is set."""
    last_msg = ""
    last_spoken_ts = 0.0
    debounce_s = float(os.getenv("GUIDANCE_DEBOUNCE_S", "1.2"))
    while not stop.is_set():
        item = bus.wait_next(poll_s)
        if item is None:
            continue
        pri, msg = item
        if msg == last_msg and (time.time() - last_spoken_ts) < debounce_s:
            continue
        last_msg = msg
        if _arabic_console():
            print(msg)
        else:
            print(f"[{label} | priority queue] {msg}")
        # Earcons for faster non-verbal awareness.
        if pri == CRITICAL:
            play_earcon("danger")
        elif "stale" in msg.lower() or "قديم" in msg:
            play_earcon("stale")
        elif "low light" in msg.lower() or "إضاءة ضعيفة" in msg:
            play_earcon("low-light")
        max_sp = elevenlabs_speak_max_priority()
        if speak is not None and pri <= max_sp:
            try:
                if _arabic_console():
                    print(f"[TTS] {msg}")
                else:
                    print(f"[{label}] [TTS] {msg}")
                speak(msg)
                last_spoken_ts = time.time()
            except Exception as e:
                if _arabic_console():
                    print(f"خطأ الصوت: {e}")
                else:
                    print(f"[{label}] TTS error: {e}")
