# SilentSpeech orchestrate plan

## Change

Build a complete local lip-reading app (`silentspeech` Python package): FastAPI + static web UI, MediaPipe mouth ROI, optional Auto-AVSR int8 ONNX inference (HF download), PyTorch CTC fine-tuning from `data/user/`, calibration flow, live streaming decode, record-for-training UI. No audio anywhere. Public GitHub repo `404andrewtaylor/SilentSpeech`.

## Architecture

- Browser webcam via `getUserMedia({ video: true, audio: false })`; frames posted to backend WebSocket/HTTP.
- MediaPipe Face Landmarker for landmarks + mouth crop; optional Auto-AVSR alignment preprocess when ONNX weights present.
- Inference: sliding-window mouth sequences → ONNX CTC (if downloaded) or trainable `LipCTC` checkpoint under `models/user/`.
- Calibration persisted to `~/.config/silentspeech/calibration.json` (or `data/calibration/profile.json`).
- Training: `python -m silentspeech.train --data data/user`.

## Acceptance commands

```bash
cd /Users/andrewtaylor/Documents/SilentSpeech && (test -f pyproject.toml || test -f requirements.txt)
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
pytest -q
python -c "from silentspeech.api.app import create_app; from fastapi.testclient import TestClient; c=TestClient(create_app()); assert c.get('/health').status_code==200; assert c.get('/api/calibration').status_code in (200,404)"
! rg -i 'sounddevice|pyaudio|audio:\s*true' silentspeech/static silentspeech/api silentspeech/vision 2>/dev/null | rg -v 'audio:\s*false'
grep -q 'audio: false' silentspeech/static/app.js
git remote -v
gh auth switch --user 404andrewtaylor && gh repo view --json url,isPrivate,nameWithOwner
python -m silentspeech --help
```

## Re-plan triggers

- Cannot create public GitHub repo after two auth attempts → document Cursor origin fallback.
- ONNX download blocked → ship PyTorch CTC + download script only (no fake text).
- Twice-failed pytest on core routes → update plan.

## User recording

Recording UI ships last in journey; product runs without user videos. Tell user to record when live+calibrate+train paths verified.