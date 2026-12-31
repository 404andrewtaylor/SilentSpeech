Pretrained Auto-AVSR visual CTC (int8 ONNX) lives in `pretrained/` after `make download-model`.

Live uses that ONNX, not `user/checkpoint.pt` (the 33-card GAP-LSTM). Optional last-layer LoRA is `user/vsr_adapter.pt` and is applied only when its sidecar says `use_live` and `crop` is `avsr_aligned`.