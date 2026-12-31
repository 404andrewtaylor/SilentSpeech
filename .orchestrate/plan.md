# Orchestrate plan

Orchestrator: parent (takeover 2026-12-31)
Executor: this session
Verifier: executor runs acceptance in this session

## Change

Ship a local real-time visual-only lip reader on this Mac (M4 Pro, MPS/CPU).

Current live path already uses Auto-AVSR visual CTC int8 ONNX (`LRS3_V_WER19.1`), not the 33-card LSTM. The remaining accuracy killer is preprocess: live crops a MediaPipe lower-face 96×96 patch, then center-crops to 88×88. Auto-AVSR training (and the ONNX model card) requires:

25 fps → BlazeFace-style keypoints (right eye, left eye, nose tip, mouth centre) → interpolate misses → ±6-frame smooth → similarity transform onto `20words_mean_face.npy` (256×256) → 96×96 mouth patch → grayscale → centre-crop 88×88 → `(x/255 − 0.421) / 0.165`.

Live UI currently posts frames every 200 ms (~5 fps). The model card reports a sharp WER jump below 25 fps.

The LoRA adapter was trained on the old unaligned user crops. After alignment changes, do not apply it live unless a new eval says it helps.

## Architecture

- Detector: existing MediaPipe Face Landmarker (478 pts). Map to Auto-AVSR’s 4 stable points.
- Aligner: `silentspeech.vision.align` matching `mpc001/auto_avsr` `preparation/detectors/mediapipe/video_process.py`.
- Model: keep `models/pretrained/lipread_ctc.int8.onnx` (already on disk, CPU ORT, ~375 ms / 150 frames).
- Decode: greedy CTC live; top-k prefix beam for offline eval if it lowers WER without missing the latency budget.
- Live: sliding window, stride decode, webcam, `audio: false`.
- Adaptation: skip 243-clip overfit unless public-eval WER improves. Do not destroy the pretrained model.
- Fallback LipCTC only if ONNX is missing.

## Data sources (legal)

- GRID audiovisual corpus, University of Sheffield: “freely available for research use.” Download one talker VCD zip + alignments (~423 MB) from `https://spandh.dcs.shef.ac.uk/gridcorpus/`. Zenodo mirror is CC BY 4.0.
- Skip LRS2/LRS3 official (BBC license form). Skip unofficial LRS3 HF mirrors.
- Skip LRW (BBC form). Skip CREMA-D GitHub VideoFlash (LFS pointers, 131-byte stubs).
- Do not scrape YouTube/TikTok of private people.
- Eval clips stay in gitignored `data/eval/`. Never commit user webcam, mouth crops, or weights.

## Acceptance checks (must run in this session)

```bash
pytest -q
curl -sS http://127.0.0.1:8765/health
python -m silentspeech.eval_public --n 40
python -m silentspeech --help
git ls-files data/user data/eval models
git log -1 --format='%H %an %ae %s'
```

Pass:

- pytest passes
- `/health` 200, `audio` false, `live_engine` starts with `onnx_vsr`
- Offline eval on public GRID clips: gold vs pred table + WER/CER (honest numbers)
- Live path uses Auto-AVSR ONNX, not the 33-card LSTM
- Public remote; no user media in `git ls-files`
- README run instructions work (`--help` or dry start)
- Server stays up on 8765

## Re-plan if

- ONNX cannot run on this Mac after a real load attempt
- GRID download is blocked
- Aligned GRID WER is worse than unaligned by a large margin (then inspect crop visually / numerically)
- Real-time FPS too low — then shorten window, increase stride, or keep greedy decode
