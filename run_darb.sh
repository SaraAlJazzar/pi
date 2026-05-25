#!/usr/bin/env bash
# Full Darb: Gemini vision (object/scene detection) + ElevenLabs TTS, no local models.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"

if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "$ROOT/.venv/bin/activate"
fi

exec python3 -m street_detection.darb_live \
  --gemini-only \
  --no-show \
  --speak \
  --now \
  "$@"
