from __future__ import annotations

import re


_PATTERNS = [
    (re.compile(r"(key=)[^&\s]+"), r"\1***"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{10,}"), "***"),
    (re.compile(r"sk_[0-9A-Za-z]+"), "***"),
    (re.compile(r"(xi-api-key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,]+", re.I), r"\1***"),
]


def redact_secrets(text: str) -> str:
    out = text or ""
    for rx, repl in _PATTERNS:
        out = rx.sub(repl, out)
    return out
