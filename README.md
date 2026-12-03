# SilentSpeech

Local **visual-only** lip reading: webcam → text. **No microphone, no audio capture, no audio processing.**

## Requirements

- Python 3.11+
- macOS (MPS) or CPU
- Webcam (for live use)

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional pretrained lip-reading weights (~203 MB, research/non-commercial LRS3 terms):

```bash
make download-model
# or: python3 -m silentspeech.download_model
```

Without downloaded weights, live decode uses a **trainable CTC model** (initialized random or your fine-tuned checkpoint). It will not emit fake sentences.

## Run

```bash
python3 -m silentspeech
# open http://127.0.0.1:8765
```

CLI options: `python3 -m silentspeech --help`

## Flow

1. **Calibrate** — face framing, lighting, landmark stability, silent viseme prompts.
2. **Live read** — preview, mouth crop, streaming partial/final text (start/stop).
3. **Record** (when ready) — on-screen prompts, video-only samples under `data/user/` (gitignored).
4. **Fine-tune** — `python3 -m silentspeech.train --data data/user --epochs 20`

Checkpoints: `models/user/`

## Audio policy

- Browser requests `getUserMedia({ video: true, audio: false })` only.
- Backend never opens audio devices; no `sounddevice` / `pyaudio` dependencies.

## Tests

```bash
pytest -q
```

## License

MIT for this application code. Pretrained Auto-AVSR-derived weights carry LRS3/BBC research terms — not for commercial use.