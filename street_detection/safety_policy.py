from __future__ import annotations

import os
from dataclasses import dataclass


CANONICAL_AR = {
    "STOP": "قف مكانك",
    "LEFT": "شوي لليسار",
    "RIGHT": "شوي لليمين",
    "STRAIGHT": "كمّل لقدّام بحذر",
    "SCAN": "لف راسك شوي يمين ويسار",
    "SLOW": "خفف شوي",
    "BACK": "ارجع نص خطوة",
    "WAIT": "استنى شوي",
}


@dataclass
class PolicyState:
    last_command: str = "SCAN"
    last_priority: int = 2
    last_spoken_ts: float = 0.0


def gait_profile() -> dict[str, str | float]:
    return {
        "speed": os.getenv("GAIT_SPEED", "normal"),
        "reaction": float(os.getenv("GAIT_REACTION_S", "0.8")),
        "side_bias": os.getenv("GAIT_SIDE_BIAS", "none"),
        "verbosity": os.getenv("GUIDANCE_VERBOSITY", "normal"),
    }


def estimate_proximity_from_bbox(x1: float, y1: float, x2: float, y2: float) -> str:
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    bottom = y2
    score = 0.7 * area + 0.3 * bottom
    if score >= 0.34:
        return "قريب"
    if score >= 0.15:
        return "متوسط"
    return "بعيد"


def apply_fail_safe(guidance: str, *, stale: bool, low_conf: bool, conflicting: bool) -> str:
    if stale or low_conf or conflicting:
        return CANONICAL_AR["STOP"]
    return guidance


def should_speak(new_command: str, new_priority: int, now_ts: float, st: PolicyState, cooldown_s: float) -> bool:
    if (now_ts - st.last_spoken_ts) < cooldown_s:
        return False
    # Speak if command changed or risk increased.
    if new_command != st.last_command:
        return True
    return new_priority < st.last_priority


def canonicalize_ar(guidance: str, command: str) -> str:
    g = (guidance or "").strip()
    canon = CANONICAL_AR.get(command)
    if not canon:
        return g
    if os.getenv("GUIDANCE_CANONICAL_ONLY", "1").strip().lower() in ("0", "false", "no"):
        return g if g else canon
    return canon
