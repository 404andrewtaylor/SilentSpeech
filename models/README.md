Pretrained Auto-AVSR visual CTC (int8 ONNX) lives in `pretrained/` after `make download-model`.

Live uses that ONNX, not `user/checkpoint.pt` (the 33-card GAP-LSTM). Optional last-layer LoRA is `user/vsr_adapter.pt` and is applied only when its sidecar says `use_live` and `crop` is `avsr_aligned`.

Public fine-tunes, if present, are PyTorch Visual CTC checkpoints under `user/` (`vsr_public_mix_heldout.best.pt`). They are gitignored. Score them with `--ckpt`. Mix GRID WER 0.153 is same-talker s1 held-out clips. Unseen talker s3: ONNX 0.394, mix 0.130. Live defaults to pretrained ONNX. Mix is optional via the live checkbox or request field `engine=mix`.
