# Orchestrate plan

Orchestrator: grok 4.6 high (parent)
Executor: cursor-grok-4.6-high
Verifier: executor runs acceptance in this session

## Change

Live was a ~3M GAP-LSTM that memorized 33 viseme cards (`models/user/checkpoint.pt`). That is not the product.

`models/pretrained/lipread_ctc.int8.onnx` **is** real Auto-AVSR visual CTC (`LRS3_V_WER19.1` encoder+CTC, int8): input `[1,1,T,88,88]`, output `[T,5049]` SPM log-probs. Full-clip greedy decode on 10 user passages already yields recognizable English (not 0/10, not only `TH`). Live ignored it whenever the card checkpoint existed.

### Fix

1. Live default = pretrained ONNX VSR. Do not load `checkpoint.pt` LipCTC when ONNX is available.
2. Live window = native T, cap 150 frames (6 s). Do **not** interpolate up to 75 card length.
3. Optional last-layer LoRA on frozen ONNX log-probs (`models/user/vsr_adapter.pt`). Enable live only if passage related ≥ pretrained; otherwise keep pretrained live.
4. `python -m silentspeech.eval_vsr` prints gold vs pred for ≥10 passages.

## Acceptance checks (must run in this session)

```bash
python -m silentspeech.eval_vsr --n 10
curl -sS http://127.0.0.1:8765/health
pytest -q
git ls-files data/user models
git log -1 --format='%H %an %ae %s'
```

Pass:

- ≥10 passage clips: recognizable English related to the prompt on **several** (not 0/10, not only TH)
- `/health` audio false; live_engine is onnx_vsr (adapter only if it helped)
- launchctl `silentspeech.local` on 8765 stays up
- pytest for the new inference path
- CODE only on origin (404andrewtaylor, no Cursor coauthor, no data/user, no large weights)

## Re-plan if

- ONNX is wrong architecture / garbage on passages after correct preprocess → download PyTorch Auto-AVSR (`Amanvir/LRS3_V_WER19.1`) or another published VSR. Do not go back to the 33-card toy.
- Mac cannot run Conformer/ONNX → write failed command output in progress.md.
