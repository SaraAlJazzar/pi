from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Wayland + OpenCV(Qt) can fail to show preview; prefer xcb unless user overrides.
if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import requests

from .cost_profile import (
    encode_bgr_for_gemini,
    gemini_compact_prompts,
    gemini_default_api_width,
    gemini_max_output_tokens,
    gemini_temperature,
)
from .elevenlabs_audio import speak_elevenlabs
from .output_schedule import PriorityOutputBus, navigation_message_priority, run_output_consumer
from .redact import redact_secrets
from .safety_policy import estimate_proximity_from_bbox


GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _gemini_arabic_jordanian() -> bool:
    """When True, prompts and on-screen safety text use Arabic (Jordanian). Set GEMINI_ARABIC=0 for English."""
    return os.getenv("GEMINI_ARABIC", "1").strip().lower() not in ("0", "false", "no", "off")


def _gemini_text_only_output() -> bool:
    """When True, Gemini returns plain guidance text (no JSON)."""
    return os.getenv("GEMINI_OUTPUT_TEXT_ONLY", "0").strip().lower() not in ("0", "false", "no", "off")


def _load_dotenv(dotenv_path: Path) -> None:
    """Lightweight .env loader (no external dependency required)."""
    if not dotenv_path.exists():
        return
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class DetectedObject:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 normalized [0,1]
    risk: str


def _bbox_center_x(obj: DetectedObject) -> float:
    x1, _, x2, _ = obj.bbox
    return (x1 + x2) / 2.0


def _bbox_area(obj: DetectedObject) -> float:
    x1, y1, x2, y2 = obj.bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _is_road_label(label: str) -> bool:
    t = (label or "").strip().lower()
    road_terms = (
        "road",
        "street",
        "lane",
        "asphalt",
        "شارع",
        "طريق",
        "رصيف",
    )
    return any(x in t for x in road_terms)


def _is_urgent_label(label: str) -> bool:
    t = (label or "").strip().lower()
    urgent_terms = (
        "car",
        "vehicle",
        "truck",
        "bus",
        "bike",
        "motor",
        "stairs",
        "stair",
        "step",
        "curb",
        "person",
        "walker",
        "wheelchair",
        "سيارة",
        "مركبة",
        "باص",
        "دراجة",
        "درج",
        "حافة",
        "رصيف",
        "شخص",
    )
    return any(x in t for x in urgent_terms)


def _closest_object(objects: list[DetectedObject]) -> DetectedObject | None:
    if not objects:
        return None
    return max(objects, key=_bbox_area)


def _apply_focus_priority(objects: list[DetectedObject], guidance: str) -> str:
    """
    Priority policy:
    1) If urgent road/hazard object exists, prioritize hazard guidance.
    2) Otherwise describe closest object to camera.
    """
    ar = _gemini_arabic_jordanian()
    if not objects:
        return guidance

    urgent: list[DetectedObject] = []
    for o in objects:
        cx = _bbox_center_x(o)
        centerish = 0.2 <= cx <= 0.8
        if (o.risk in ("high", "medium") and centerish) or _is_urgent_label(o.label):
            urgent.append(o)

    if urgent:
        top = max(urgent, key=_bbox_area)
        if ar:
            return f"قف مكانك. في {top.label} قدّامك وبحتاج انتباه فوري."
        return f"Stop. Urgent hazard ahead: {top.label}."

    top = _closest_object(objects)
    if top is None:
        return guidance
    if _is_road_label(top.label):
        # If closest is just road-like surface, keep existing guidance.
        return guidance
    if ar:
        return f"الأقرب عليك: {top.label}. كمّل بحذر."
    return f"Closest object: {top.label}. Move carefully."


def _fallback_guidance(objects: list[DetectedObject], text: str) -> str:
    """Override vague guidance with simple directional instructions from boxes."""
    ar = _gemini_arabic_jordanian()
    t = (text or "").lower()
    raw = text or ""
    has_dir = any(
        k in t
        for k in (
            "left",
            "right",
            "stop",
            "straight",
            "يسار",
            "يمين",
            "قف",
            "توقف",
            "مباشر",
            "أمام",
        )
    )
    is_vague = ("street" in t or "شارع" in raw) and not has_dir
    if not objects:
        if ar:
            return raw or "ما في عائق واضح قدامك. امشي ببطء وبانتباه."
        return raw or "No close obstacle detected. Keep straight carefully."
    if not is_vague and has_dir:
        return text

    # Use biggest box as closest proxy.
    top = max(objects, key=_bbox_area)
    cx = _bbox_center_x(top)
    risk = top.risk
    if ar:
        if risk == "high" and 0.35 <= cx <= 0.65:
            return f"قف. في {top.label} قدامك بنص المسار."
        if cx < 0.35:
            return f"{top.label} قدامك على اليسار. روح شوي لليمين."
        if cx > 0.65:
            return f"{top.label} قدامك على اليمين. روح شوي لليسار."
        return f"{top.label} قدامك بالنص. بطّئ وانحرف شوي يمين أو يسار."
    if risk == "high" and 0.35 <= cx <= 0.65:
        return f"Stop. {top.label} is directly ahead in your path."
    if cx < 0.35:
        return f"{top.label} ahead on left. Keep slight right."
    if cx > 0.65:
        return f"{top.label} ahead on right. Keep slight left."
    return f"{top.label} ahead in center. Slow down and keep slight left or right."


def _normalize_command(guidance: str) -> str:
    t = (guidance or "").lower()
    raw = guidance or ""
    if "stop" in t or "hold position" in t:
        return "STOP"
    if any(w in raw for w in ("قف", "توقف", "لا تتحرك", "ثبت مكانك", "وقف")):
        return "STOP"
    if "left" in t or "يسار" in raw:
        return "LEFT"
    if "right" in t or "يمين" in raw:
        return "RIGHT"
    if "straight" in t or "مباشر" in raw or "أمام" in raw:
        return "STRAIGHT"
    return "SCAN"


def _frame_quality(frame) -> tuple[float, float]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return brightness, sharpness


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gemini-powered street object detection and guidance for blind walking support."
    )
    p.add_argument(
        "source",
        type=str,
        help="Image path or camera index (e.g. 0).",
    )
    p.add_argument("--model", type=str, default="gemini-2.5-flash")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument(
        "--camera-interval",
        type=float,
        default=5.0,
        help="Seconds between Gemini vision requests in camera mode (default 5).",
    )
    p.add_argument(
        "--request-timeout",
        type=float,
        default=float(os.getenv("GEMINI_REQUEST_TIMEOUT", "45")),
        help="HTTP timeout seconds per Gemini call.",
    )
    p.add_argument(
        "--api-width",
        type=int,
        default=gemini_default_api_width(),
        help="Max width before JPEG (smaller = fewer image tokens). 0 = native. Env: GEMINI_API_WIDTH.",
    )
    p.add_argument("--min-confidence", type=float, default=0.35)
    p.add_argument("--max-stale-seconds", type=float, default=4.0, help="If no fresh result in this time, switch to safe fallback.")
    p.add_argument("--min-brightness", type=float, default=40.0, help="Minimum grayscale mean to trust frame.")
    p.add_argument("--min-sharpness", type=float, default=40.0, help="Minimum Laplacian variance to trust frame.")
    p.add_argument("--command-cooldown", type=float, default=1.0, help="Minimum seconds between command changes.")
    p.add_argument(
        "--project",
        type=Path,
        default=Path("/home/saraaljazzar/data/runs/gemini_blind_guide"),
    )
    p.add_argument("--name", type=str, default="exp")
    p.add_argument("--show", action="store_true", help="Show frames in a preview window.")
    p.add_argument(
        "--speak",
        action="store_true",
        help="Speak narration via ElevenLabs (ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID); queued with danger-first priority.",
    )
    p.add_argument("--eleven-timeout", type=float, default=120.0, help="HTTP timeout for ElevenLabs TTS when --speak is set.")
    return p.parse_args()


def _prompt_for_blind_guidance() -> str:
    if _gemini_text_only_output():
        return _prompt_guidance_text_only()
    if _gemini_arabic_jordanian():
        return _prompt_arabic_jordanian_compact() if gemini_compact_prompts() else _prompt_arabic_jordanian()
    return _prompt_english_compact() if gemini_compact_prompts() else _prompt_english()


def _prompt_guidance_text_only() -> str:
    if _gemini_arabic_jordanian():
        return (
            "أنت مساعد ملاحة لمستخدم كفيف. رجّع نص إرشاد فقط (بدون JSON وبدون markdown). "
            "اكتب جملة قصيرة جداً بلهجة أردنية عامية توضح كيف يمشي الآن بناءً على المشهد أمامه. "
            "ركّز على الاتجاه والأمان: قف/ثبت مكانك/شوي يمين/شوي يسار/كمّل لقدّام بحذر. "
            "إذا في نص واضح بورقة/لافتة/شاشة قدامه، اقرأه باختصار ضمن نفس الرد. "
            "إذا غير متأكد، اختَر الأمان وقل: قف مكانك."
        )
    return (
        "You are a blind-navigation assistant. Return plain guidance text only "
        "(no JSON, no markdown), one short actionable sentence about how to walk now. "
        "Prioritize safety; if uncertain, say hold position."
    )


def _prompt_english() -> str:
    return (
        "You are a conservative computer-vision assistant for blind smart-glasses navigation. "
        "Input is first-person wearable camera and may have blur, glare, low light, and partial occlusion. "
        "The user may be in street/outdoor, home/indoor, school/classroom, office, or corridor environments. "
        "Describe what is directly in FRONT of the user and give short, actionable guidance. "
        "Do NOT give generic summaries like only saying 'street' or 'room'. "
        "Prioritize immediate walking hazards and navigational landmarks: person, chair, table, desk, door, wall, stairs, step edge, curb, pole, vehicle, bike, debris, bags, floor obstacles, narrow passage, crossing path. "
        "Return STRICT JSON ONLY with this schema:\n"
        "{\n"
        '  "objects": [\n'
        "    {\n"
        '      "label": "string",\n'
        '      "confidence": 0.0,\n'
        '      "bbox": [x1, y1, x2, y2],\n'
        '      "risk": "low|medium|high",\n'
        '      "position": "left|center|right"\n'
        "    }\n"
        "  ],\n"
        '  "environment": "street|indoor|home|classroom|office|corridor|unknown",\n'
        '  "movement_blockers": ["short phrases for obstacles that can prevent movement"],\n'
        '  "safe_path": "left|center|right|unclear",\n'
        '  "primary_hazard": "main thing directly ahead or none",\n'
        '  "guidance": "short actionable sentence for walking safely with direction",\n'
        '  "walking_plan": ["2-4 short sequential actions to follow"],\n'
        '  "held_items": ["short descriptions of items in nearby people hands"],\n'
        '  "readable_text": "short OCR text if visible (paper/sign/screen), else empty",\n'
        '  "hand_item_intent": "crossing_with_item|static_with_item|unknown"\n'
        "}\n"
        "bbox coordinates must be normalized floats in [0,1]. "
        "If no relevant objects are visible, return empty objects and guidance. "
        "Guidance must include one of: keep straight, slight left, slight right, stop, hold position. "
        "If uncertain, prefer 'hold position' rather than risky advice."
    )


def _prompt_english_compact() -> str:
    return (
        "Blind-navigation first-person camera. JSON only, no markdown. "
        "Max 6 objects. movement_blockers ≤3 short strings. walking_plan ≤3 steps. "
        "One-sentence guidance with direction (stop/hold/left/right/straight). "
        "Schema: {\"objects\":[{\"label\":\"\",\"confidence\":0,\"bbox\":[x1,y1,x2,y2],"
        "\"risk\":\"low|medium|high\",\"position\":\"left|center|right\"}],"
        "\"environment\":\"\",\"movement_blockers\":[],\"safe_path\":\"left|center|right|unclear\","
        "\"primary_hazard\":\"\",\"guidance\":\"\",\"walking_plan\":[],\"held_items\":[],\"readable_text\":\"\",\"hand_item_intent\":\"\"}. "
        "bbox normalized [0,1]. Prioritize walking hazards."
    )


def _prompt_arabic_jordanian() -> str:
    return (
        "أنت مساعد رؤية حاسوبية حذر لنظارات ذكية تساعد المستخدم الكفيف في الأردن. "
        "الصورة من كاميرا أمامية (منظور شخصي) وقد تكون ضبابية أو بإضاءة ضعيفة أو جزئياً محجوبة. "
        "المستخدم ممكن يكون بالشارع أو البيت أو المدرسة أو المكتب أو الممر. "
        "صف اللي قدام المستخدم مباشرة وبجمل قصيرة وواضحة بلهجة أردنية عامية طبيعية. "
        "استخدم لهجة يومية أردنية فقط، وتجنّب العربية الفصحى الرسمية. "
        "اكتب التوجيه كأنك بتحكي مباشرة مع الشخص: مثل (شوي لليسار، امشِ لقدّام بهدوء، وقف مكانك، ارجع نص خطوة). "
        "إذا في شخص قريب وماسك غرض بإيده، اذكر الغرض بوصف قصير. "
        "إذا في ورقة أو لافتة أو شاشة والنص واضح، اقرأ النص بإيجاز. "
        "ممنوع تكتب أي كلمة إنجليزية في أي حقل نصي داخل JSON. "
        "ركّز على مخاطر المشي الفورية: شخص، كرسي، طاولة، باب، حائط، درج، حافة، رصيف، عمود، سيارة، دراجة، حطام، شنط، عوائق أرضية، ممر ضيق. "
        "ارجع JSON فقط بدون شرح قبله أو بعده، بنفس المفاتيح الإنجليزية التالية (للبرمجة) لكن كل القيم النصية بالعربية فقط:\n"
        "{\n"
        '  "objects": [\n'
        "    {\n"
        '      "label": " وصف قصير بالعربية الاردنية العامية",\n'
        '      "confidence": 0.0,\n'
        '      "bbox": [x1, y1, x2, y2],\n'
        '      "risk": "low أو medium أو high فقط بالأحرف الإنجليزية الصغيرة",\n'
        '      "position": "left أو center أو right فقط بالأحرف الإنجليزية الصغيرة"\n'
        "    }\n"
        "  ],\n"
        '  "environment": "وصف قصير بالعربية (شارع، بيت، صف، مكتب، ممر، غير واضح)",\n'
        '  "movement_blockers": ["عبارات قصيرة بالعربية"],\n'
        '  "safe_path": "left أو center أو right أو unclear بالإنجليزي الصغير فقط",\n'
        '  "primary_hazard": "بالعربية أو none إذا ما في خطر رئيسي",\n'
        '  "guidance": "جملة واحدة قصيرة بلهجة أردنية تذكر اسم الجسم المهم/الأقرب واتجاهه، ثم توجيه مشي واضح",\n'
        '  "walking_plan": ["2-4 خطوات بالعربية بالترتيب"],\n'
        '  "held_items": ["أغراض واضحة بإيدين الأشخاص القريبين"],\n'
        '  "readable_text": "النص المقروء من ورقة/لافتة/شاشة إن كان واضح، وإلا نص فارغ",\n'
        '  "hand_item_intent": "crossing_with_item أو static_with_item أو unknown"\n'
        "}\n"
        "إحداثيات bbox أرقام عشرية بين 0 و 1 فقط. "
        "لا تكتب guidance عام مثل كمّل لقدّام فقط إذا في جسم واضح؛ لازم تذكر label الجسم مثل كرسي/كوب/درج ومكانه. "
        "إذا ما في أجسام مهمة، رجّع objects فاضي و guidance مناسب. "
        "إذا مو متأكد، فضّل \"اثبت مكانك\" أو \"وقف\" بدل نصائح خطرة."
    )


def _prompt_arabic_jordanian_compact() -> str:
    return (
        "رؤية لمستخدم كفيف (كاميرا أمامية). رجّع JSON فقط بدون markdown. "
        "كل النصوص عربي أردني عامي فقط (مش فصحى)؛ مفاتيح JSON كما بالمثال. "
        "حد أقصى 6 objects؛ movement_blockers حتى 3؛ walking_plan حتى 3 خطوات؛ guidance جملة واحدة تذكر label الجسم المهم/الأقرب ومكانه ثم الاتجاه. "
        "أسلوب التوجيه يكون لطيف وواضح ومباشر بلهجة أردنية: (شوي يمين/يسار، كمّل لقدّام بحذر، وقف مكانك). "
        '{"objects":[{"label":"","confidence":0,"bbox":[x1,y1,x2,y2],'
        '"risk":"low|medium|high","position":"left|center|right"}],'
        '"environment":"","movement_blockers":[],"safe_path":"left|center|right|unclear",'
        '"primary_hazard":"none أو وصف","guidance":"","walking_plan":[],"held_items":[],"readable_text":"","hand_item_intent":""}. '
        "bbox بين 0 و1. ركّز على مخاطر المشي. إذا في جسم واضح لا تخلي guidance عام؛ اذكر اسمه ومكانه. ممنوع إنجليزي داخل القيم النصية."
    )


def _prompt_ocr_reading() -> str:
    if _gemini_arabic_jordanian():
        return (
            "أنت مساعد قراءة نصوص لنظارات ذكية يستخدمها شخص كفيف. "
            "المطلوب الأساسي: اقرأ أي نص واضح قدام الكاميرا من ورقة، لافتة، شاشة، علبة، كتاب، أو بطاقة. "
            "رجّع JSON فقط بدون markdown وبنفس المفاتيح: "
            '{"objects":[{"label":"","confidence":0,"bbox":[x1,y1,x2,y2],"risk":"low|medium|high","position":"left|center|right"}],'
            '"environment":"","movement_blockers":[],"safe_path":"left|center|right|unclear",'
            '"primary_hazard":"none أو وصف","guidance":"","walking_plan":[],"held_items":[],"readable_text":"","hand_item_intent":""}. '
            "ضع النص المقروء كاملاً قدر الإمكان في readable_text. "
            "إذا النص غير واضح، خلي readable_text فاضي واكتب في guidance: قرّب النص وخليه بنص الكاميرا. "
            "إذا في خطر مشي واضح جداً اذكره في guidance باختصار، لكن أولوية هذا الوضع هي القراءة."
        )
    return (
        "You are an OCR assistant for smart glasses used by a blind person. "
        "Read any visible text in front of the camera from paper, signs, screens, labels, books, or cards. "
        "Return JSON only with keys objects, environment, movement_blockers, safe_path, primary_hazard, guidance, walking_plan, held_items, readable_text, hand_item_intent. "
        "Put the readable text in readable_text. If unclear, readable_text is empty and guidance says to move the text closer and center it."
    )


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        # remove possible leading language tag
        if text.startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {
            "objects": [],
            "guidance": "ما رجّعش جيميني JSON صالح."
            if _gemini_arabic_jordanian()
            else "No structured response from Gemini.",
        }
    raw = text[start : end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "objects": [],
            "guidance": "ما قدرت أقرأ رد جيميني كـ JSON."
            if _gemini_arabic_jordanian()
            else "Could not parse Gemini JSON response.",
        }


def _call_gemini(api_key: str, model: str, image_bytes: bytes, timeout_s: float) -> dict[str, Any]:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    url = GEMINI_API_URL.format(model=model)
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": _prompt_for_blind_guidance()},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": b64,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "maxOutputTokens": gemini_max_output_tokens(),
            "temperature": gemini_temperature(),
        },
    }
    r = requests.post(url, params={"key": api_key}, json=payload, timeout=timeout_s)
    r.raise_for_status()
    data = r.json()
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return {
            "objects": [],
            "guidance": "جيميني ما رجّع نص."
            if _gemini_arabic_jordanian()
            else "Gemini returned no text output.",
        }
    if _gemini_text_only_output():
        return {"objects": [], "guidance": str(text).strip()}
    return _extract_json(text)


def _call_gemini_ocr(api_key: str, model: str, image_bytes: bytes, timeout_s: float) -> dict[str, Any]:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    url = GEMINI_API_URL.format(model=model)
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": _prompt_ocr_reading()},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ],
        "generationConfig": {
            "maxOutputTokens": gemini_max_output_tokens(),
            "temperature": gemini_temperature(),
        },
    }
    r = requests.post(url, params={"key": api_key}, json=payload, timeout=timeout_s)
    r.raise_for_status()
    data = r.json()
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return {"objects": [], "readable_text": "", "guidance": "جيميني ما رجّع نص."}
    return _extract_json(text)


def _decode_objects(parsed: dict[str, Any], min_conf: float) -> tuple[list[DetectedObject], str]:
    objects: list[DetectedObject] = []
    for o in parsed.get("objects", []):
        try:
            label = str(o.get("label", "unknown"))
            conf = float(o.get("confidence", 0.0))
            if conf < min_conf:
                continue
            b = o.get("bbox", [0, 0, 0, 0])
            x1, y1, x2, y2 = [float(v) for v in b]
            x1 = max(0.0, min(1.0, x1))
            y1 = max(0.0, min(1.0, y1))
            x2 = max(0.0, min(1.0, x2))
            y2 = max(0.0, min(1.0, y2))
            risk = str(o.get("risk", "low")).lower()
            if risk not in {"low", "medium", "high"}:
                risk = "low"
            objects.append(DetectedObject(label=label, confidence=conf, bbox=(x1, y1, x2, y2), risk=risk))
        except Exception:
            continue
    guidance = str(parsed.get("guidance", "امشي بحذر." if _gemini_arabic_jordanian() else "Proceed carefully."))
    primary_hazard = str(parsed.get("primary_hazard", "")).strip()
    ph_l = primary_hazard.lower()
    if primary_hazard and ph_l not in ("none", "n/a", "لا يوجد", "بدون", "لا شيء", "unknown"):
        if _gemini_arabic_jordanian():
            guidance = f"{guidance} الخطر الرئيسي: {primary_hazard}."
        else:
            guidance = f"{guidance} Main hazard: {primary_hazard}."
    guidance = _fallback_guidance(objects, guidance)
    guidance = _apply_focus_priority(objects, guidance)

    held_items = parsed.get("held_items", [])
    if not isinstance(held_items, list):
        held_items = []
    held_items = [str(x).strip() for x in held_items if str(x).strip()]

    readable_text = str(parsed.get("readable_text", "")).strip()
    if readable_text.lower() in ("none", "n/a", "unknown", "لا يوجد", "ما في", "لا شيء"):
        readable_text = ""

    hand_intent = str(parsed.get("hand_item_intent", "")).strip()
    if _gemini_arabic_jordanian():
        extras: list[str] = []
        if held_items:
            extras.append(f"اللي بإيد الشخص: {', '.join(held_items[:3])}")
        if readable_text:
            extras.append(f"النص المقروء: {readable_text[:180]}")
        if hand_intent:
            extras.append(f"نية الحركة: {hand_intent}")
        # Proximity cue from largest detected object.
        if objects:
            top = max(objects, key=_bbox_area)
            px = estimate_proximity_from_bbox(*top.bbox)
            extras.append(f"المسافة التقريبية: {px}")
        if readable_text:
            # Prioritize reading whenever readable text appears.
            guidance = f"النص المقروء: {readable_text[:220]}"
        elif extras:
            guidance = f"{guidance} {'؛ '.join(extras)}."
    else:
        extras = []
        if held_items:
            extras.append(f"Held items: {', '.join(held_items[:3])}")
        if readable_text:
            extras.append(f"Readable text: {readable_text[:180]}")
        if readable_text:
            guidance = f"Readable text: {readable_text[:220]}"
        elif extras:
            guidance = f"{guidance} {'; '.join(extras)}."
    return objects, guidance


def _narrate_for_user(objects: list[DetectedObject], guidance: str) -> str:
    """Create a clear text output describing obstacles and navigation action."""
    if not objects:
        return f"Obstacles: none clearly detected. Navigation: {guidance}"

    def side_of(obj: DetectedObject) -> str:
        cx = _bbox_center_x(obj)
        if cx < 0.35:
            return "left"
        if cx > 0.65:
            return "right"
        return "center"

    ranked = sorted(objects, key=lambda o: _bbox_area(o), reverse=True)[:4]
    parts = []
    for o in ranked:
        parts.append(f"{o.label} ({o.risk}, {side_of(o)}, {o.confidence:.2f})")
    obstacles_text = "; ".join(parts)
    return f"Obstacles: {obstacles_text}. Navigation: {guidance}"


def _narrate_environment(parsed: dict[str, Any], objects: list[DetectedObject], guidance: str) -> str:
    """Narration focused on movement blockers and how to walk."""
    ar = _gemini_arabic_jordanian()
    # User-facing speech should be guidance-only.
    g = (guidance or "").strip()
    if g:
        return g
    env = str(parsed.get("environment", "غير واضح" if ar else "unknown")).strip() or ("غير واضح" if ar else "unknown")
    blockers = parsed.get("movement_blockers", [])
    if not isinstance(blockers, list):
        blockers = []
    blockers = [str(b).strip() for b in blockers if str(b).strip()]
    safe_path = str(parsed.get("safe_path", "unclear")).strip().lower() or "unclear"
    walking_plan = parsed.get("walking_plan", [])
    if not isinstance(walking_plan, list):
        walking_plan = []
    walking_plan = [str(step).strip() for step in walking_plan if str(step).strip()]

    if not blockers and objects:
        ranked = sorted(objects, key=lambda o: _bbox_area(o), reverse=True)[:3]
        blockers = [f"{o.label} ({o.risk})" for o in ranked]

    none_b = "ما في معوق واضح" if ar else "none obvious"
    blockers_text = ", ".join(blockers) if blockers else none_b
    sep = " ← " if ar else " -> "
    plan_text = sep.join(walking_plan[:4]) if walking_plan else guidance
    if ar:
        # Voice output should be walk-instructions only, in a kind Jordanian tone.
        walk_only = plan_text.strip() or guidance.strip() or "ثبت مكانك شوي."
        walk_only = walk_only.replace(" -> ", "، ثم ")
        walk_only = walk_only.replace(" ← ", "، ثم ")
        return walk_only
    return (
        f"Environment: {env}. "
        f"Movement blockers: {blockers_text}. "
        f"Safe path: {safe_path}. "
        f"How to walk: {plan_text}."
    )


def navigation_narration_from_jpeg_bytes(
    jpeg_bytes: bytes,
    *,
    api_key: str,
    model: str = "gemini-2.5-flash",
    min_confidence: float = 0.35,
    request_timeout: float = 12.0,
) -> tuple[str, dict[str, Any]]:
    """Run Gemini vision navigation once; return spoken narration + raw parsed JSON dict."""
    parsed = _call_gemini(api_key, model, jpeg_bytes, request_timeout)
    objects, guidance = _decode_objects(parsed, min_confidence)
    narration = _narrate_environment(parsed, objects, guidance)
    return narration, parsed


def _risk_color(risk: str) -> tuple[int, int, int]:
    if risk == "high":
        return (0, 0, 255)  # red in BGR
    if risk == "medium":
        return (0, 165, 255)  # orange
    return (0, 200, 0)  # green


def _draw(frame, objects: list[DetectedObject], guidance: str) -> Any:
    h, w = frame.shape[:2]
    out = frame.copy()
    for obj in objects:
        x1, y1, x2, y2 = obj.bbox
        p1 = (int(x1 * w), int(y1 * h))
        p2 = (int(x2 * w), int(y2 * h))
        color = _risk_color(obj.risk)
        cv2.rectangle(out, p1, p2, color, 2)
        label = f"{obj.label} {obj.confidence:.2f} [{obj.risk}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        ty = max(0, p1[1] - th - 6)
        cv2.rectangle(out, (p1[0], ty), (p1[0] + tw + 6, ty + th + 6), color, -1)
        cv2.putText(out, label, (p1[0] + 3, ty + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    if guidance:
        box_h = 44
        cv2.rectangle(out, (0, h - box_h), (w, h), (30, 30, 30), -1)
        gprefix = "إرشاد: " if _gemini_arabic_jordanian() else "Guidance: "
        cv2.putText(
            out,
            f"{gprefix}{guidance[:120]}",
            (10, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def _ui_request_state_label(state: str) -> str:
    if not _gemini_arabic_jordanian():
        return state
    m = {
        "idle": "جاهز",
        "analyzing": "تحليل",
        "updated": "محدّث",
        "low-light": "إضاءة ضعيفة",
        "blurry": "صورة مش واضحة",
        "stale": "التحليل قديم",
        "error": "خطأ",
    }
    return m.get(state, state)


def _ui_command_label(cmd: str) -> str:
    if not _gemini_arabic_jordanian():
        return cmd
    m = {"STOP": "قف", "LEFT": "يسار", "RIGHT": "يمين", "STRAIGHT": "أمام", "SCAN": "مسح"}
    return m.get(cmd, cmd)


def run_image_mode(args: argparse.Namespace, api_key: str) -> None:
    src = Path(args.source).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"Image not found: {src}")
    img = cv2.imread(str(src))
    if img is None:
        raise RuntimeError(f"Failed to read image: {src}")
    jpg_bytes = encode_bgr_for_gemini(img, max_width=args.api_width)

    parsed = _call_gemini(
        api_key=api_key,
        model=args.model,
        image_bytes=jpg_bytes,
        timeout_s=args.request_timeout,
    )
    objects, guidance = _decode_objects(parsed, min_conf=args.min_confidence)
    narration = _narrate_environment(parsed, objects, guidance)
    out = _draw(img, objects, guidance)

    out_dir = args.project / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{src.stem}_gemini_guide.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"Saved: {out_path}")
    print(f"Objects: {len(objects)}")
    print(f"Guidance: {guidance}")
    print(f"Narration: {narration}")

    if args.show:
        cv2.imshow("Gemini Blind Guide", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_camera_mode(args: argparse.Namespace, api_key: str) -> None:
    cam_idx = int(args.source)
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {cam_idx}")

    out_dir = args.project / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    ar = _gemini_arabic_jordanian()
    print(
        "تشغيل الإرشاد المباشر. اضغط q للخروج."
        if ar
        else "Gemini live guidance started. Press q to quit."
    )

    last_call = 0.0
    cached_objects: list[DetectedObject] = []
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
    last_command_change_ts = 0.0
    cached_parsed: dict[str, Any] = {}
    last_output_sig: tuple[int, str] | None = None

    output_bus = PriorityOutputBus()
    output_stop = threading.Event()
    speak_fn = None
    if getattr(args, "speak", False):
        ekey = os.getenv("ELEVENLABS_API_KEY", "").strip()
        evid = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
        emid = os.getenv("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5").strip()
        eto = float(getattr(args, "eleven_timeout", 120.0))
        if ekey and evid:

            def _speak(m: str, _k: str = ekey, _v: str = evid, _mid: str = emid, _t: float = eto) -> None:
                speak_elevenlabs(m, api_key=_k, voice_id=_v, model_id=_mid, timeout_s=_t)

            speak_fn = _speak
        else:
            print("Note: --speak set but ELEVENLABS_API_KEY / ELEVENLABS_VOICE_ID missing; queued print only.")

    out_thread = threading.Thread(
        target=run_output_consumer,
        kwargs={
            "bus": output_bus,
            "stop": output_stop,
            "speak": speak_fn,
            "poll_s": 0.2,
            "label": "gemini-live",
        },
        daemon=True,
        name="nav-output-consumer",
    )
    out_thread.start()
    print(
        ("مخرجات: طابور أولويات (الخطر أولاً) → طباعة" + (" + ElevenLabs" if speak_fn else "") + ".")
        if ar
        else ("Output: priority queue (0=danger/safety first) → print" + (" + ElevenLabs" if speak_fn else "") + ".")
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.time()

        # Non-blocking polling for previous request completion.
        if req_future is not None and req_future.done():
            try:
                parsed = req_future.result()
                cached_parsed = parsed
                cached_objects, cached_guidance = _decode_objects(parsed, min_conf=args.min_confidence)
                cached_narration = _narrate_environment(parsed, cached_objects, cached_guidance)
                next_cmd = _normalize_command(cached_guidance)
                if next_cmd != cached_command and (now - last_command_change_ts) >= args.command_cooldown:
                    cached_command = next_cmd
                    last_command_change_ts = now
                request_state = "updated"
                last_update_ts = now
            except Exception as e:
                cached_parsed = {}
                safe_e = redact_secrets(str(e))
                cached_guidance = (f"خطأ جيميني: {safe_e}" if ar else f"Gemini error: {safe_e}")
                cached_narration = (
                    f"المشهد غير معروف. معوقات الحركة غير معروفة. طريقة المشي: {cached_guidance}"
                    if ar
                    else f"Environment unknown. Movement blockers unknown. How to walk: {cached_guidance}"
                )
                cached_command = "STOP"
                request_state = "error"
            req_future = None

        # Launch a new request only when interval elapsed and no in-flight request.
        if req_future is None and (now - last_call >= args.camera_interval):
            brightness, sharpness = _frame_quality(frame)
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
            elif sharpness < args.min_sharpness:
                cached_guidance = (
                    "الصورة مش واضحة. ثبت مكانك وبطّئ حركة راسك."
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
            else:
                jpg_bytes = encode_bgr_for_gemini(frame, max_width=args.api_width)
                req_future = executor.submit(
                    _call_gemini,
                    api_key,
                    args.model,
                    jpg_bytes,
                    args.request_timeout,
                )
                last_call = now
                request_state = "analyzing"

        if last_update_ts > 0 and (now - last_update_ts) > args.max_stale_seconds:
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

        pri = navigation_message_priority(
            parsed=cached_parsed,
            objects=cached_objects,
            guidance=cached_guidance,
            command=cached_command,
            request_state=request_state,
        )
        sig = (pri, cached_narration)
        if last_output_sig != sig:
            last_output_sig = sig
            output_bus.publish(pri, cached_narration)

        vis = _draw(frame, cached_objects, cached_guidance)
        qn = output_bus.pending_count()
        st_lbl = _ui_request_state_label(request_state)
        cmd_lbl = _ui_command_label(cached_command)
        if ar:
            gem_line = f"جيميني: {st_lbl}"
            cmd_line = f"أمر: {cmd_lbl}"
            q_line = f"طابور: {qn} (أولوية {pri})"
        else:
            gem_line = f"Gemini: {request_state}"
            cmd_line = f"Command: {cached_command}"
            q_line = f"OutQ: {qn} (pri {pri})"
        cv2.putText(
            vis,
            gem_line,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            cmd_line,
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            q_line,
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 255, 200),
            2,
            cv2.LINE_AA,
        )
        if args.show:
            cv2.imshow("Gemini Blind Guide", vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    if req_future is not None:
        req_future.cancel()
    executor.shutdown(wait=False, cancel_futures=True)
    output_stop.set()
    out_thread.join(timeout=4.0)
    cap.release()
    if args.show:
        cv2.destroyAllWindows()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def main() -> None:
    args = parse_args()
    _load_dotenv(_project_root() / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Please set GEMINI_API_KEY in your environment.")

    if args.source.isdigit():
        run_camera_mode(args, api_key)
    else:
        run_image_mode(args, api_key)


if __name__ == "__main__":
    main()
