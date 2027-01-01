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

Public eval clips (GRID talker s1, University of Sheffield research release, ~423 MB VCD plus optional 720x576 high-quality video). Unseen-talker GRID s3 lives under `data/eval/grid_s3/`:

```bash
make download-eval
# or: python3 -m silentspeech.download_eval
python3 -m silentspeech.download_eval --grid-hq --ravdess --ravdess-actors 1,2 --cremad --lm
python3 -m silentspeech.download_eval --talker s3 --dest data/eval/grid_s3 --grid-hq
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
python3 -m silentspeech.eval_public --n 40 --sample random --seed 0   # GRID open CTC, seeded random 40
python3 -m silentspeech.eval_public --heldout-union --seeds 0-9 --quiet-rows  # GRID seeds 0-9 held-out union
python3 -m silentspeech.eval_public --data data/eval/grid_s3 --n 0 --quiet-rows  # unseen talker s3, all clips
python3 -m silentspeech.eval_public --n 40 --sample first             # alphabetical first 40; on s1 this is all "bin blue"
python3 -m silentspeech.eval_public --n 40 --lm english
python3 -m silentspeech.eval_ravdess --per-actor                      # two fixed sentences, per actor
python3 -m silentspeech.eval_cremad --n 0 --split heldout             # CREMA-D actors 1071-1091
```

Fine-tune (PyTorch LRS3 visual CTC; weights stay in gitignored `models/`):

```bash
python3 -m silentspeech.cache_crops --grid-s1-train
python3 -m silentspeech.train_public --grid --grid-s1-train --cremad --ravdess --cremad-repeat 2 --ravdess-repeat 6 --freeze-frontend --epochs 3 --lr 5e-6 --out models/user/vsr_public_mix_heldout.pt
python3 -m silentspeech.eval_public --heldout-union --seeds 0-9 --ckpt models/user/vsr_public_mix_heldout.best.pt
```

Prints gold vs prediction plus corpus WER/CER. These public sets are **not** ordinary unconstrained speech, and none of them is a live-webcam score:

- GRID is a 51-word command grammar (`bin blue at f two now`). Alphabetical first-40 on talker s1 is cherry-picked `bin blue...`. Use `--sample random`.
- RAVDESS speech video is two sentences only: “kids are talking by the door” and “dogs are sitting by the door”. Report per-actor WER. Only actors 01-02 are on disk now; do not quote a 01-24 mean unless those actors are downloaded again.
- CREMA-D is 12 fixed studio sentences. Prefer the actor-held-out split. A low WER on that closed set is not product accuracy.
- GRID grammar decoding is closed 51-word matching. It is not open-vocabulary accuracy.
- Live webcam WER has not been measured in this environment. The camera stays gated behind Enable camera / Live Start.

This Mac, Auto-AVSR aligned crops, greedy CTC unless noted. None of these numbers is live-webcam WER or unconstrained ordinary-speech product accuracy.

Train / eval split used for the adapted checkpoint:

- GRID train: talker s2 VCD (960 clips; 40 s2 clips held for val) plus talker s1 HQ clips that are **not** in the union of random-40 seeds 0-9 (669 clips). Eval is that 331-clip held-out union. **Same talker s1**, held-out clips. Mix WER 0.153 is same-talker s1, not an unseen-talker score.
- GRID unseen talker: s3 HQ, 1000 clips. Not used in train. ONNX WER 0.394, mix WER 0.130. Mix 0.153 remains **same-talker s1**.
- CREMA-D train: actors 1001-1070 (836 clips). Held-out eval: actors 1071-1091 (251 clips).
- RAVDESS train: actor 01. Held-out eval: actor 02.
- GRID s2-only fine-tune did not transfer to s1 (seed 0 WER 0.817) and wrecked CREMA-D held-out (WER 0.933). Live stays on the pretrained int8 ONNX.

Aligned-crop stats on 40 GRID HQ random clips and 40 CREMA-D clips: zero failed crops on both sets. GRID HQ is 720x576, mean crop intensity 149 / std 29. CREMA-D is 480x360, mean 163 / std 47. GRID WER was a model/vocab problem, not missing mouths.

| Eval | n | WER | CER | What it actually is |
|---|---|---|---|---|
| GRID s1 all HQ clips, pretrained ONNX | 1000 | 0.633 | 0.466 | full talker s1, open CTC decode |
| GRID s1 seeds 0-9, pretrained ONNX | 40 x 10 | mean 0.635 | — | std 0.019; min 0.604 (seed 7); max 0.671 (seed 1); seed 0 = 0.608 |
| GRID s1 held-out union, adapted mix | 331 | 0.153 | 0.112 | **same-talker s1**; seeds 0-9 union; clips excluded from train |
| GRID s1 seeds 0-9, adapted mix | 40 x 10 | mean 0.150 | — | **same-talker s1**; std 0.023; min 0.108; max 0.179; seed 0 = 0.146 |
| GRID s3 all HQ clips, pretrained ONNX | 1000 | 0.394 | 0.276 | unseen talker s3, not used in train |
| GRID s3 all HQ clips, adapted mix | 1000 | 0.130 | 0.098 | unseen talker s3; mix wins vs ONNX on this talker |
| CREMA-D held-out actors 1071-1091, pretrained ONNX | 251 | 0.123 | 0.063 | closed 12 studio sentences, unseen actors |
| CREMA-D held-out actors 1071-1091, adapted mix | 251 | 0.091 | 0.059 | same held-out actors; still 12 sentences |
| RAVDESS actor 01 local, pretrained ONNX | 60 | 0.156 | 0.130 | two fixed sentences |
| RAVDESS actor 02 local, pretrained ONNX | 60 | 0.186 | 0.133 | two fixed sentences, held-out actor |
| RAVDESS actor 02 local, adapted mix | 60 | 0.189 | 0.143 | two fixed sentences, held-out actor |

Pretrained GRID greedy often emits LRS3-like nonsense (`bin blue in r nine again` → `PIMBO CAN I IT`). Gold GRID text is not in the pretrained CTC n-best list. The adapted checkpoint proposes GRID words on held-out s1 clips and on unseen talker s3. GRID remains a 51-word grammar, CREMA-D remains 12 sentences, and RAVDESS remains two sentences. Live read still defaults to pretrained open-vocabulary greedy CTC. The live page has an optional mix checkbox, default off, and a GRID grammar checkbox for GRID-style prompts; leave both off for ordinary speech.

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
