# Darb — Raspberry Pi API bundle

Self-contained copy of **Darb** for **Raspberry Pi Zero 2 W** (or Pi 3/4): **Gemini** for vision/object detection and guidance, **ElevenLabs** for Arabic TTS. **No local YOLO weights** and no PyTorch.

## Contents

```
pi-deploy/
├── street_detection/     # Python package (12 modules)
├── requirements-pi.txt
├── .env.example          # copy to .env and add API keys
├── install_pi.sh         # apt + venv + pip
├── run_darb.sh           # main app (recommended)
├── run_voice_assistant.sh
├── darb.service.example  # optional auto-start
└── README.md
```

## Quick start on the Pi

1. Copy this entire `pi-deploy` folder to the Pi, e.g. `~/pi-deploy`.
2. On the Pi:

```bash
cd ~/pi-deploy
bash install_pi.sh
nano .env    # GEMINI_API_KEY, ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID
./run_darb.sh
```

3. Connect **USB camera** (or Pi Camera) and **USB mic/speaker**. Ensure Wi‑Fi works (APIs need internet).

## What each script runs

| Script | Code | Purpose |
|--------|------|---------|
| `./run_darb.sh` | `street_detection.darb_live` | Continuous camera → Gemini every `DARB_GEMINI_INTERVAL` s → ElevenLabs; mic wake words (درب / اقرأ) |
| `./run_voice_assistant.sh` | `street_detection.voice_assistant` | Wake phrase → single frame → Gemini → speak |

Both use `--gemini-only` / `DARB_GEMINI_ONLY=1` so no `.pt` model files are required.

## Manual run

```bash
cd ~/pi-deploy
source .venv/bin/activate
export PYTHONPATH="$PWD"
python3 -m street_detection.darb_live --gemini-only --no-show --speak --now --device-path /dev/video0
```

## Copy to Pi from your PC

```bash
scp -r pi-deploy pi@<pi-ip>:~/
```

Or zip and transfer:

```bash
cd Darb && zip -r pi-deploy.zip pi-deploy -x "*.venv*"
```

## Hardware

- Raspberry Pi **Zero 2 W** with **64-bit** Raspberry Pi OS
- 5V 2.5A+ power supply
- Camera: `/dev/video0` or Pi Camera
- USB audio (mic + speaker); `mpv` plays TTS

## Troubleshooting

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD"
python3 -c "from street_detection.doctor import check_runtime; print(check_runtime())"
v4l2-ctl --list-devices
arecord -l && aplay -l
```

- Camera: try `./run_darb.sh --device-path /dev/video0`
- Mic: set `STT_DEVICE_INDEX=0` in `.env`
- Slow network: increase `DARB_GEMINI_INTERVAL=5` in `.env`

## Sync from main repo

When you update Darb on your PC, refresh this bundle:

```bash
cd Darb
for f in darb_live.py gemini_blind_guide.py elevenlabs_audio.py voice_assistant.py \
  cost_profile.py live_camera_both.py output_schedule.py safety_policy.py \
  session_log.py audio_cues.py redact.py doctor.py; do
  cp "street_detection/$f" "pi-deploy/street_detection/"
done
```
