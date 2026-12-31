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
python3 -m silentspeech.eval_public --n 40                 # greedy CTC, open vocabulary, GRID
python3 -m silentspeech.eval_public --n 40 --beam 8
python3 -m silentspeech.eval_public --n 40 --lm english    # public LibriSpeech 3-gram rescoring
python3 -m silentspeech.eval_public --n 40 --lm grid       # GRID 51-word grammar + CTC likelihood
python3 -m silentspeech.eval_public --n 10 --unaligned     # old lower-face crop, for comparison
python3 -m silentspeech.eval_ravdess --n 60                # ordinary two-sentence talking heads
```

Prints gold vs prediction plus corpus WER/CER. GRID talker s1, first 40 clips, Auto-AVSR aligned crops, this machine:

| Decode | WER | CER |
|---|---|---|
| GRID greedy CTC, no LM | 0.713 | 0.499 |
| GRID beam 8, no LM | 0.713 | 0.505 |
| GRID + LibriSpeech 3-gram | 0.704 | 0.498 |
| GRID grammar + CTC likelihood | 0.163 | 0.077 |
| RAVDESS actor 01 ordinary sentences, greedy | 0.156 | 0.130 |
| RAVDESS + LibriSpeech 3-gram | 0.156 | 0.128 |

GRID open-vocabulary WER stays near 0.71 because those clips are 6-word command sentences, not ordinary speech. The 0.163 GRID-grammar number is a closed 51-word demo and is not general accuracy. On RAVDESS studio talking heads saying “kids are talking by the door” / “dogs are sitting by the door”, the same live ONNX model scores WER 0.156. Live read defaults to open-vocabulary greedy CTC. The live page has a GRID grammar checkbox for GRID-style prompts; leave it off for ordinary speech.

LRS2/LRS3/TED official video still needs a BBC form and was not downloaded. Stronger public checkpoints were loaded on this Mac: fp32 `LRS3_V_WER19.1` matched the int8 ONNX greedy text, and a multi-corpus Auto-AVSR Conformer scored GRID WER 0.704. A transformer LM from the Auto-AVSR recipe raised GRID WER to 0.762. The same fp32 + transformer LM decode scored RAVDESS WER 0.136, but it takes about 4 s per clip on this CPU and is not the live path. Live read stays int8 ONNX greedy CTC.

## Audio policy

- Browser requests `getUserMedia({ video: true, audio: false })` only after you click **Enable camera** (Calibrate / Record) or **Start** (Live) — never on page load or tab switch.
- Backend never opens audio devices; no `sounddevice` / `pyaudio` dependencies.

## Tests

```bash
pytest -q
```

## License

MIT for this application code. Pretrained Auto-AVSR-derived weights carry LRS3/BBC research terms — not for commercial use. GRID eval video stays local and is not part of this repository.
