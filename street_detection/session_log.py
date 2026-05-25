from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .redact import redact_secrets


class SessionLogger:
    def __init__(self, name: str) -> None:
        if os.getenv("SESSION_LOG_ENABLED", "1").strip().lower() in ("0", "false", "no"):
            self.path = None
            return
        root = Path(os.getenv("SESSION_LOG_DIR", str(Path.home() / ".cache" / "street_detection" / "logs")))
        root.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        self.path = root / f"{name}_{ts}.jsonl"

    def write(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        rec = {"ts": time.time(), "event": event, **fields}
        line = redact_secrets(json.dumps(rec, ensure_ascii=False))
        self.path.write_text((self.path.read_text(encoding="utf-8") if self.path.exists() else "") + line + "\n", encoding="utf-8")
