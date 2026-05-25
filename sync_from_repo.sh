#!/usr/bin/env bash
# Run from Darb repo root: bash pi-deploy/sync_from_repo.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$REPO/pi-deploy/street_detection"
SRC="$REPO/street_detection"
mkdir -p "$DEST"
for f in darb_live.py gemini_blind_guide.py elevenlabs_audio.py voice_assistant.py \
  cost_profile.py live_camera_both.py output_schedule.py safety_policy.py \
  session_log.py audio_cues.py redact.py doctor.py; do
  cp "$SRC/$f" "$DEST/$f"
done
# Pi bundle uses a minimal __init__.py (do not overwrite)
cp "$REPO/pi-deploy/street_detection/__init__.py" "$DEST/__init__.py" 2>/dev/null || true
cp "$REPO/pi-deploy/street_detection/__main__.py" "$DEST/__main__.py" 2>/dev/null || true
echo "Synced $(ls -1 "$DEST"/*.py | wc -l) modules into pi-deploy/street_detection/"
