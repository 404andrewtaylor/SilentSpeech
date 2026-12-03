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

Live decode uses that **pretrained visual CTC**, not the small GAP-LSTM that overfit 33 viseme cards. Optional last-layer LoRA lives at `models/user/vsr_adapter.pt` and is applied only if it does not hurt sentence decode:

```bash
python3 -m silentspeech.train_vsr --data data/user
python3 -m silentspeech.eval_vsr --n 10
```

Without downloaded weights, live falls back to an untrained CTC head (low confidence, no fake sentences).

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
4. **Adapt** — `python3 -m silentspeech.train_vsr --data data/user` (LoRA on frozen Auto-AVSR; pretrained stays live if adaptation hurts)

Checkpoints / adapter: `models/user/` (gitignored)

## Audio policy

- Browser requests `getUserMedia({ video: true, audio: false })` only.
- Backend never opens audio devices; no `sounddevice` / `pyaudio` dependencies.

## Tests

```bash
pytest -q
```

## License

MIT for this application code. Pretrained Auto-AVSR-derived weights carry LRS3/BBC research terms — not for commercial use.