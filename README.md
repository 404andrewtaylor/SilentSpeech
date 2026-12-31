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

Public eval clips (GRID talker s1, University of Sheffield research release, ~423 MB VCD plus optional 720x576 high-quality video):

```bash
make download-eval
# or: python3 -m silentspeech.download_eval
python3 -m silentspeech.download_eval --grid-hq --ravdess --ravdess-actors 1,2 --cremad --lm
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
python3 -m silentspeech.eval_public --n 40 --sample random --seed 0   # GRID open vocab, seeded random 40
python3 -m silentspeech.eval_public --n 40 --sample first             # alphabetical first 40; on s1 this is all "bin blue"
python3 -m silentspeech.eval_public --n 40 --lm english
python3 -m silentspeech.eval_ravdess --per-actor                      # two fixed sentences, per actor
python3 -m silentspeech.eval_cremad --n 0                             # CREMA-D 12-sentence studio set, all local clips
```

Prints gold vs prediction plus corpus WER/CER. These public sets are **not** ordinary unconstrained speech, and none of them is a live-webcam score:

- GRID is a 51-word command grammar (`bin blue at f two now`). Alphabetical first-40 on talker s1 is cherry-picked `bin blue...`. Use `--sample random`.
- RAVDESS speech video is two sentences only: “kids are talking by the door” and “dogs are sitting by the door”. Report per-actor WER.
- CREMA-D is 12 fixed studio sentences. A low WER on that closed set is not product accuracy.
- GRID grammar decoding is closed 51-word matching. It is not open-vocabulary accuracy.
- Live webcam WER has not been measured in this environment. The camera stays gated behind Enable camera / Live Start.

This Mac, Auto-AVSR aligned crops, greedy CTC unless noted. None of these numbers is live-webcam WER or unconstrained ordinary-speech product accuracy.

| Eval | n | WER | CER | What it actually is |
|---|---|---|---|---|
| GRID s1 random 40, seed 0, VCD 360x288 | 40 | 0.637 | 0.482 | 51-word command grammar, open CTC decode |
| GRID s1 random 40, seed 0, HQ 720x576 | 40 | 0.608 | 0.457 | same sample, sharper video |
| GRID s1 random 40 HQ + LibriSpeech 3-gram | 40 | 0.600 | 0.435 | LM cannot recover GRID gold |
| RAVDESS actors 01-24, per actor | 60 each | 0.144–0.481 | — | two fixed sentences only |
| RAVDESS actors 01-24 mean | 1440 | 0.257 | — | not ordinary speech |
| CREMA-D local neutral | 1087 | 0.108 | 0.058 | closed 12 studio sentences |

GRID greedy often emits LRS3-like nonsense (`bin blue in r nine again` → `PIMBO CAN I IT`). Gold GRID text round-trips through the tokenizer, but its CTC likelihood is far worse than greedy, and gold is not in the CTC n-best list. RAVDESS actor 01 WER 0.156 is one easy talker on two sentences; actor 19 is 0.481. CREMA-D 0.108 is 12 repeated sentences, not a diverse transcript set. Live read defaults to open-vocabulary greedy CTC. The live page has a GRID grammar checkbox for GRID-style prompts; leave it off for ordinary speech.

LRS2/LRS3/TED official video still needs a BBC form and was not downloaded.

## Audio policy

- Browser requests `getUserMedia({ video: true, audio: false })` only after you click **Enable camera** (Calibrate / Record) or **Start** (Live) — never on page load or tab switch.
- Backend never opens audio devices; no `sounddevice` / `pyaudio` dependencies.

## Tests

```bash
pytest -q
```

## License

MIT for this application code. Pretrained Auto-AVSR-derived weights carry LRS3/BBC research terms — not for commercial use. GRID eval video stays local and is not part of this repository.
