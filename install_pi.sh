#!/usr/bin/env bash
# One-time setup on Raspberry Pi OS (64-bit recommended). Run: bash install_pi.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "==> System packages (apt)"
sudo apt update
sudo apt install -y \
  python3 python3-venv python3-dev python3-pip python3-picamera2 \
  build-essential \
  ffmpeg mpv \
  libportaudio2 portaudio19-dev libasound2-dev \
  v4l-utils rpicam-apps

echo "==> Python venv (system-site-packages for picamera2)"
python3 -m venv .venv --system-site-packages
# shellcheck source=/dev/null
source .venv/bin/activate
pip install --upgrade pip wheel
pip install -r requirements-pi.txt

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env from .env.example — edit it and add your API keys."
fi

chmod +x run_darb.sh run_voice_assistant.sh install_pi.sh

echo ""
echo "Done. Next steps:"
echo "  1. nano .env          # add GEMINI_API_KEY, ELEVENLABS_*"
echo "  2. ./run_darb.sh      # full navigation"
echo "  Optional: ./run_voice_assistant.sh"
