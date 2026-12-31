from pathlib import Path

import numpy as np
import torch

from silentspeech.config import Settings
from silentspeech.inference.decoder import decode_avsr_tokens, encode_avsr_text
from silentspeech.inference.onnx_vsr import OnnxVsrEngine
from silentspeech.inference.streaming import StreamingDecoder
from silentspeech.inference.vsr_adapter import CtcLoraAdapter, adapter_use_live, apply_adapter_numpy, save_adapter
from silentspeech.models.lip_ctc import LipCTC


def test_encode_avsr_text_roundtrip_words(tmp_path: Path):
    pieces = ["<blank>", "<unk>", "▁HI", "THERE", "▁MOON", "<eos>"]
    p = tmp_path / "tokens.json"
    p.write_text(__import__("json").dumps(pieces))
    ids = encode_avsr_text("hi moon", p)
    assert ids == [2, 4]
    assert decode_avsr_tokens(ids, p) == "HI MOON"


def test_identity_adapter_does_not_change_argmax():
    adapter = CtcLoraAdapter(n_classes=8, rank=2)
    logp = np.random.randn(5, 8).astype(np.float32)
    out = apply_adapter_numpy(logp, adapter)
    assert np.argmax(out, axis=-1).tolist() == np.argmax(logp, axis=-1).tolist()


def test_adapter_use_live_sidecar(tmp_path: Path):
    path = tmp_path / "vsr_adapter.pt"
    adapter = CtcLoraAdapter(n_classes=8, rank=2)
    save_adapter(adapter, path, use_live=False, extra={"pretrained_related": 5, "adapter_related": 3})
    assert adapter_use_live(path) is False
    save_adapter(adapter, path, use_live=True)
    assert adapter_use_live(path) is False  # missing aligned-crop marker
    save_adapter(adapter, path, use_live=True, extra={"crop": "avsr_aligned"})
    assert adapter_use_live(path) is True


def test_streaming_ignores_adapter_when_use_live_false(tmp_path: Path):
    path = tmp_path / "vsr_adapter.pt"
    adapter = CtcLoraAdapter(n_classes=8, rank=2)
    save_adapter(adapter, path, use_live=False)
    settings = Settings(
        user_checkpoint=tmp_path / "missing-user.pt",
        onnx_model=tmp_path / "missing.onnx",
        tokens_json=tmp_path / "missing-tokens.json",
        vsr_adapter=path,
        window_frames=8,
        stride_frames=1,
    )
    dec = StreamingDecoder(settings)
    assert dec._adapter_live is False
    assert dec.live_engine in {"lip_ctc_untrained", "lip_ctc"}


def test_streaming_prefers_onnx_over_card_checkpoint(tmp_path: Path):
    ckpt = tmp_path / "checkpoint.pt"
    model = LipCTC()
    torch.save({"state_dict": model.state_dict(), "num_classes": model.fc.out_features}, ckpt)
    settings = Settings(
        user_checkpoint=ckpt,
        onnx_model=tmp_path / "missing.onnx",
        tokens_json=tmp_path / "missing-tokens.json",
        vsr_adapter=tmp_path / "missing-adapter.pt",
        window_frames=8,
        stride_frames=1,
    )
    dec = StreamingDecoder(settings)
    dec.onnx._available = True

    def fake_infer(vid, adapter=None):
        return "PRETRAINED_VSR", 0.8

    def fake_encode(frames):
        assert len(frames) == 8
        return np.zeros((1, 1, len(frames), 88, 88), dtype=np.float32)

    dec.onnx.infer = fake_infer  # type: ignore[method-assign]
    dec.onnx.encode_window = fake_encode  # type: ignore[method-assign]
    for _ in range(8):
        dec.push_frame(np.zeros((96, 96), dtype=np.uint8))
    text, conf, _ = dec.decode_step()
    assert text == "PRETRAINED_VSR"
    assert conf == 0.8


def test_onnx_engine_unavailable_without_file(tmp_path: Path):
    settings = Settings(
        onnx_model=tmp_path / "no.onnx",
        tokens_json=tmp_path / "no.json",
        user_checkpoint=tmp_path / "no.pt",
        vsr_adapter=tmp_path / "no-adapter.pt",
    )
    eng = OnnxVsrEngine(settings)
    assert eng.available is False
    assert eng.infer(np.zeros((1, 1, 8, 88, 88), dtype=np.float32)) == ("", 0.0)
