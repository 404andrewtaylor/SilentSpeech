# Orchestrate plan

Orchestrator: grok 4.6 high (parent)
Executor: cursor-grok-4.6-high
Verifier: executor runs acceptance in this session

## Change

Finish the product loop after the recording session:

1. Keep on-screen prompt labels (tolerate a few missed/mis-mouthed words). Drop only unusable clips (exclude/bad, empty crops, tiny n_frames, face-lost majority, CTC length mismatch).
2. Fine-tune LipCTC on `data/user` for 20 epochs on MPS. Checkpoint only at `models/user/checkpoint.pt` (gitignored). First 20-epoch run died after epoch 4 (loss 3.04→2.90) with no weights saved — agent shell/pipeline killed. Repair: save every epoch, MPS empty_cache, run as `launchctl submit -l silentspeech.train`. Completed: epoch 20 loss=2.8519. Then `launchctl remove silentspeech.train` so it did not respawn. Restarted `silentspeech.local` to load the checkpoint.
3. Live decode must load that checkpoint (already prefers `_user_loaded` over ONNX).
4. Restart `launchctl` job `silentspeech.local` only after the checkpoint exists so 8765 serves the new weights.
5. Push code/docs/orchestrate after each coherent fix. Never commit `data/user/**` media, `*.npy`, `*.pt`, `*.onnx`, `.env`, secrets.

## Acceptance checks (must run in this session)

```bash
git ls-files data/user models
curl -sS http://127.0.0.1:8765/api/recordings
python -m silentspeech.train --data data/user --epochs 20 --out models/user/checkpoint.pt
curl -sS http://127.0.0.1:8765/health
pytest -q
git status -sb
git log -1 --format='%H %an %ae %s'
```

Pass criteria:

- `git ls-files data/user models` is only README/.gitkeep
- recordings count is the on-disk set (244 items; 243 trainable after v01 drop)
- train exits 0, writes `models/user/checkpoint.pt`, prints epoch losses (not a 1-step stub)
- `/health` is 200 with `user_checkpoint: true` and `audio: false`
- pytest passes
- origin/main has the latest code SHA; working tree has no unpushed code

## Re-plan if

- train OOM / CTC crash twice on MPS → cut batch size or force CPU CTC (already has CPU fallback) and rerun
- live `/health` stays `user_checkpoint: false` after restart → path/cwd of launchctl job is wrong
- decode still uses ONNX after checkpoint load → `_user_loaded` path is broken
- overlay/API 500s on live frames → isolate decode exceptions (already wrapped)

## Honesty

A 243-clip personal set will not be SOTA. Pipeline success is silent text from the user checkpoint, not hardcoded sentences.
