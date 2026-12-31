# SilentSpeech

Local **visual-only** lip reading: webcam → text. **No microphone, no audio capture, no audio processing.**

Live decode uses pretrained **Auto-AVSR visual CTC** (LRS3, int8 ONNX) with Auto-AVSR mouth alignment: MediaPipe keypoints → similarity transform onto the 20-word mean face → 96×96 mouth patch → 88×88 crop. The old 33-card GAP-LSTM is not the live engine. Optional GRID grammar decoding scores the 64 000 legal GRID sentences with the CTC likelihood; it is for GRID-style prompts, not open speech.

## Requirements

- Python 3.11+
- macOS (Apple Silicon MPS/CPU) or CPU
- Webcam (for live use)
- ~1 GB disk for the ONNX weights + a GRID eval talker

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Pretrained lip-reading weights (~203 MB, LRS3 research / non-commercial terms):

```bash
make download-model
# or: python3 -m silentspeech.download_model
```

Public eval clips (GRID talker s1, University of Sheffield research release, ~423 MB):

```bash
make download-eval
# or: python3 -m silentspeech.download_eval
```

GRID is freely available for research use. LRS2/LRS3/LRW official releases need a BBC license form and are not downloaded here.

## Run

```bash
python3 -m silentspeech
# open http://127.0.0.1:8765
```

CLI options: `python3 -m silentspeech --help`

Detached local server: `scripts/run_server.sh`

## Flow

1. **Live read** — webcam preview, Auto-AVSR aligned mouth crop, streaming captions. Start/stop. Target ~25 fps capture.
2. **Calibrate** — face framing, lighting, landmark stability, silent viseme prompts.
3. **Record** (optional) — on-screen prompts, video-only samples under `data/user/` (gitignored). New recordings store aligned 96×96 crops.

## Eval

```bash
python3 -m silentspeech.eval_public --n 40                 # greedy CTC, open vocabulary
python3 -m silentspeech.eval_public --n 40 --beam 8
python3 -m silentspeech.eval_public --n 40 --lm grid       # GRID 51-word grammar + CTC likelihood
python3 -m silentspeech.eval_public --n 10 --unaligned     # old lower-face crop, for comparison
```

Prints gold vs prediction plus corpus WER/CER. GRID talker s1, first 40 clips, Auto-AVSR aligned crops, this machine:

| Decode | WER | CER |
|---|---|---|
| Greedy CTC, no LM | 0.713 | 0.499 |
| Beam 8, no LM | 0.713 | 0.505 |
| GRID grammar + CTC likelihood | 0.163 | 0.077 |

GRID sentences are a different domain from LRS3 TED talks, so open-vocabulary WER is worse than the published LRS3 19.1% (that number also uses beam search + an RNN language model). `--lm grid` only helps GRID-style 6-word prompts. Live read defaults to open-vocabulary greedy CTC. The live page has a GRID grammar checkbox for those prompts; leave it off for ordinary speech.

## Audio policy

- Browser requests `getUserMedia({ video: true, audio: false })` only.
- Backend never opens audio devices; no `sounddevice` / `pyaudio` dependencies.

## Tests

```bash
pytest -q
```

## License

MIT for this application code. Pretrained Auto-AVSR-derived weights carry LRS3/BBC research terms — not for commercial use. GRID eval video stays local and is not part of this repository.
