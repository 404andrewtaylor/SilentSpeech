from pathlib import Path

import numpy as np
import torch

from silentspeech.config import Settings
from silentspeech.inference.streaming import StreamingDecoder
from silentspeech.models.lip_ctc import LipCTC


def _settings(tmp_path: Path, checkpoint: Path | None = None, onnx: Path | None = None) -> Settings:
    return Settings(
        user_checkpoint=checkpoint or (tmp_path / "missing-user.pt"),
        onnx_model=onnx or (tmp_path / "missing.onnx"),
        tokens_json=tmp_path / "missing-tokens.json",
        window_frames=8,
    )


def _fill(dec: StreamingDecoder, n: int) -> None:
    for _ in range(n):
        dec.push_frame(np.zeros((96, 96), dtype=np.uint8))


def test_decode_uses_user_checkpoint_not_onnx(tmp_path: Path):
    ckpt = tmp_path / "checkpoint.pt"
    model = LipCTC()
    torch.save({"state_dict": model.state_dict(), "num_classes": model.fc.out_features, "epochs": 1}, ckpt)
    dec = StreamingDecoder(_settings(tmp_path, checkpoint=ckpt))
    assert dec._user_loaded is True
    dec.onnx._available = True

    def fake_infer(_vid):
        return "FROM_ONNX", 1.0

    dec.onnx.infer = fake_infer  # type: ignore[method-assign]
    _fill(dec, 8)
    text, _conf, _final = dec.decode_step()
    assert text != "FROM_ONNX"


def test_decode_falls_back_to_onnx_without_checkpoint(tmp_path: Path):
    dec = StreamingDecoder(_settings(tmp_path))
    assert dec._user_loaded is False
    dec.onnx._available = True

    def fake_infer(_vid):
        return "FROM_ONNX", 0.9

    def fake_encode(_frames):
        return np.zeros((1, 1, 8, 88, 88), dtype=np.float32)

    dec.onnx.infer = fake_infer  # type: ignore[method-assign]
    dec.onnx.encode_window = fake_encode  # type: ignore[method-assign]
    _fill(dec, 8)
    text, conf, _final = dec.decode_step()
    assert text == "FROM_ONNX"
    assert conf == 0.9
