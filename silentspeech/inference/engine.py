"""Load ONNX live engine or a PyTorch fine-tune checkpoint."""

from __future__ import annotations

from pathlib import Path

from silentspeech.config import Settings, get_settings
from silentspeech.inference.onnx_vsr import OnnxVsrEngine
from silentspeech.inference.torch_vsr import DEFAULT_CKPT, TorchVsrEngine


def load_vsr_engine(
    settings: Settings | None = None,
    *,
    ckpt: Path | str | None = None,
    torch_pretrained: bool = False,
):
    settings = settings or get_settings()
    if ckpt or torch_pretrained:
        path = Path(ckpt) if ckpt else DEFAULT_CKPT
        engine = TorchVsrEngine(settings, ckpt_path=path)
        engine.engine_name = "torch_vsr"  # type: ignore[attr-defined]
        return engine
    engine = OnnxVsrEngine(settings)
    engine.engine_name = "onnx_vsr"  # type: ignore[attr-defined]
    return engine
