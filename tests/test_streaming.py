from pathlib import Path

import numpy as np
import torch

from silentspeech.config import Settings
from silentspeech.inference.streaming import (
    StreamingDecoder,
    min_decode_frames,
    resample_to_length,
    sliding_window_starts,
)
from silentspeech.models.lip_ctc import LipCTC


def _settings(tmp_path: Path, checkpoint: Path | None = None, onnx: Path | None = None, **kwargs) -> Settings:
    kwargs.setdefault("window_frames", 8)
    kwargs.setdefault("stride_frames", 1)
    return Settings(
        user_checkpoint=checkpoint or (tmp_path / "missing-user.pt"),
        onnx_model=onnx or (tmp_path / "missing.onnx"),
        tokens_json=tmp_path / "missing-tokens.json",
        vsr_adapter=tmp_path / "missing-adapter.pt",
        mix_checkpoint=kwargs.pop("mix_checkpoint", tmp_path / "missing-mix.pt"),
        **kwargs,
    )


def _fill(dec: StreamingDecoder, n: int) -> None:
    for _ in range(n):
        dec.push_frame(np.zeros((96, 96), dtype=np.uint8))


def test_decode_uses_onnx_not_user_checkpoint(tmp_path: Path):
    ckpt = tmp_path / "checkpoint.pt"
    model = LipCTC()
    torch.save({"state_dict": model.state_dict(), "num_classes": model.fc.out_features, "epochs": 1}, ckpt)
    dec = StreamingDecoder(_settings(tmp_path, checkpoint=ckpt))
    dec.onnx._available = True
    dec.live_engine = "onnx_vsr"

    def fake_infer(_vid, adapter=None):
        return "FROM_ONNX", 1.0

    def fake_encode(_frames):
        return np.zeros((1, 1, 8, 88, 88), dtype=np.float32)

    dec.onnx.infer = fake_infer  # type: ignore[method-assign]
    dec.onnx.encode_window = fake_encode  # type: ignore[method-assign]
    _fill(dec, 8)
    text, _conf, _final = dec.decode_step()
    assert text == "FROM_ONNX"
    assert dec.live_engine.startswith("onnx_vsr")


def test_default_decoder_does_not_select_mix(tmp_path: Path):
    dec = StreamingDecoder(_settings(tmp_path))
    assert dec.use_mix is False
    assert dec.mix is None
    dec.onnx._available = True
    dec._select_engine()
    assert dec.live_engine == "onnx_vsr"


def test_optional_mix_falls_back_to_onnx_without_ckpt(tmp_path: Path):
    settings = _settings(tmp_path, mix_checkpoint=tmp_path / "missing-mix.pt")
    dec = StreamingDecoder(settings, use_mix=True)
    assert dec.use_mix is True
    assert dec.mix is None
    dec.onnx._available = True
    dec._select_engine()
    assert dec.live_engine == "onnx_vsr"


def test_decode_falls_back_to_onnx_without_checkpoint(tmp_path: Path):
    dec = StreamingDecoder(_settings(tmp_path))
    assert dec._user_loaded is False
    dec.onnx._available = True

    def fake_infer(_vid, adapter=None):
        return "FROM_ONNX", 0.9

    def fake_encode(_frames):
        return np.zeros((1, 1, 8, 88, 88), dtype=np.float32)

    dec.onnx.infer = fake_infer  # type: ignore[method-assign]
    dec.onnx.encode_window = fake_encode  # type: ignore[method-assign]
    _fill(dec, 8)
    text, conf, _final = dec.decode_step()
    assert text == "FROM_ONNX"
    assert conf == 0.9


def test_resample_to_length_interpolates_short_clip():
    frames = [np.full((96, 96), i, dtype=np.uint8) for i in range(50)]
    out = resample_to_length(frames, 75)
    assert len(out) == 75
    assert out[0][0, 0] == 0
    assert out[-1][0, 0] == 49
    long = resample_to_length(frames + frames, 75)
    assert len(long) == 75
    assert long[0][0, 0] == 25


def test_sliding_window_starts_short_and_long():
    assert sliding_window_starts(75, 75, 15) == [0]
    starts = sliding_window_starts(144, 75, 15)
    assert starts[0] == 0
    assert starts[-1] == 144 - 75
    assert 15 in {b - a for a, b in zip(starts, starts[1:-1])}


def test_default_window_is_sentence_length():
    s = Settings()
    assert s.window_frames == 100
    assert s.stride_frames == 12
    assert min_decode_frames(100) == 25


def test_decode_step_keeps_native_frame_count(tmp_path: Path):
    ckpt = tmp_path / "checkpoint.pt"
    model = LipCTC()
    torch.save({"state_dict": model.state_dict(), "num_classes": model.fc.out_features, "epochs": 1}, ckpt)
    dec = StreamingDecoder(
        _settings(tmp_path, checkpoint=ckpt, window_frames=75, stride_frames=1)
    )
    shapes: list[tuple[int, ...]] = []
    orig = dec._torch_model.forward

    def wrapped(x):
        shapes.append(tuple(x.shape))
        return orig(x)

    dec._torch_model.forward = wrapped  # type: ignore[method-assign]
    _fill(dec, 50)
    dec.decode_step()
    assert shapes, "fallback LipCTC should run on native T"
    assert shapes[0][2] == 50


def test_stride_reuses_last_decode(tmp_path: Path):
    ckpt = tmp_path / "checkpoint.pt"
    model = LipCTC()
    torch.save({"state_dict": model.state_dict(), "num_classes": model.fc.out_features, "epochs": 1}, ckpt)
    dec = StreamingDecoder(
        _settings(tmp_path, checkpoint=ckpt, window_frames=8, stride_frames=4)
    )
    calls = {"n": 0}
    orig = dec._torch_model.forward

    def wrapped(x):
        calls["n"] += 1
        return orig(x)

    dec._torch_model.forward = wrapped  # type: ignore[method-assign]
    _fill(dec, 8)
    dec.decode_step()
    _fill(dec, 2)
    dec.decode_step()
    assert calls["n"] == 1
    _fill(dec, 2)
    dec.decode_step()
    assert calls["n"] == 2
