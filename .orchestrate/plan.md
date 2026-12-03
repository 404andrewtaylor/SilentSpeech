# Orchestrate plan

Orchestrator: grok 4.6 high (parent)
Executor: cursor-grok-4.6-high
Verifier: executor runs acceptance in this session

## Change

Held-in training-clip decode was empty (cards) or `TH` (passages). That is a train/decode bug, not “small data.”

### Diagnosed root cause (evidence)

- Vocab/blank/greedy mapping is correct (blank=0, `VOCAB[k-1]`). Not tokens.json, not ONNX, not SPM vs char.
- Previous LipCTC LSTM input was `96*22*22=46464` → **97.6M params** (97.3M LSTM).
- 20 epochs at 1e-4: loss 3.03→2.85. Checkpoint decode: **98.2% frames argmax blank**.
- Cards T=75: all blank → `''`. Passages: frames 0–1 emit T then H, rest blank → `TH`.
- Shuffled-frame passage still decoded `TH` — sequence-length prior, not visemes.
- Sampler **downweighted** the short 3-word cards CTC needs as curriculum.

### Fix

1. Spatial GAP to 128-d per frame, GroupNorm (batch 2–4), blank bias −2. ~3.0M params.
2. Upsample cards 10×; first 25% of epochs cards-only.
3. Default lr 1e-3, AdamW, no weight decay. Retrain from scratch (`--no-resume`).
4. Held-in greedy decode logged each epoch. `--eval-only` / beam available.
5. Do not hardcode sentences. Keep `data/user` and checkpoints gitignored.

## Acceptance checks (must run in this session)

```bash
git ls-files data/user models
curl -sS http://127.0.0.1:8765/api/recordings
python -m silentspeech.train --eval-only
curl -sS http://127.0.0.1:8765/health
pytest -q
git status -sb
git log -1 --format='%H %an %ae %s'
```

Pass criteria:

- Majority of 3-word cards (v02–v34) greedy-decode text recognizably related to the prompt
- Live window matches training (75 frames); 75-frame clips and sliding windows still decode
- Some passage sentences related, not a universal TH/blank — **if a freeze-encoder/resume attempt fails, keep the 33/33 card checkpoint as live default and document the limit (do not claim SOTA)**
- `/health` 200 with `user_checkpoint: true` and `audio: false`
- pytest passes
- origin/main has the latest code SHA; no `data/user` media or `*.pt` committed

## Re-plan if

- card related rate still < 50% after 50 epochs → raise lr or extend card-only phase
- MPS OOM → batch size 2
- live `/health` user_checkpoint false after restart → launchctl cwd/path
