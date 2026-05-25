#!/usr/bin/env bash
# Simpler loop: wake phrase → one camera frame → Gemini → ElevenLabs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"

if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "$ROOT/.venv/bin/activate"
fi

exec python3 -m street_detection.voice_assistant --mode mic --capture camera "$@"
