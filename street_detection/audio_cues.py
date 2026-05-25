from __future__ import annotations

import os
import shutil
import subprocess


_FREQ = {
    "danger": 1040,
    "analyzing": 520,
    "stale": 420,
    "low-light": 360,
}


def _enabled() -> bool:
    return os.getenv("EARCONS_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")


def play_earcon(state: str) -> None:
    if not _enabled():
        return
    freq = _FREQ.get(state)
    if freq is None:
        return
    # Prefer sox 'play', else terminal bell.
    if shutil.which("play"):
        subprocess.run(["play", "-q", "-n", "synth", "0.07", "sine", str(freq)], check=False)
        return
    print("\a", end="", flush=True)
