"""PyTorch Auto-AVSR visual CTC loaded from the public LRS3 checkpoint.

The live int8 ONNX graph is frozen. Fine-tuning needs the matching encoder +
CTC head in PyTorch. Weights stay under gitignored models/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from silentspeech.config import Settings, get_settings
from silentspeech.inference.decoder import decode_avsr_tokens, greedy_ctc
from silentspeech.vision.roi import center_crop_88, normalize_avsr

VENDOR_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "auto_avsr"
DEFAULT_CKPT = Path("models/pretrained/hf/LRS3_V_WER19.1/model.pth")
ODIM = 5049


def _ensure_vendor() -> None:
    root = str(VENDOR_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


class VisualCtc(nn.Module):
    """Conv3d-ResNet frontend + linear + Conformer encoder + CTC."""

    def __init__(self, odim: int = ODIM) -> None:
        super().__init__()
        _ensure_vendor()
        from espnet.nets.pytorch_backend.encoder.conformer_encoder import ConformerEncoder
        from espnet.nets.pytorch_backend.frontend.resnet import video_resnet
        from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask

        self.frontend = video_resnet()
        self.proj = nn.Linear(512, 768)
        self.encoder = ConformerEncoder(
            attention_dim=768,
            attention_heads=12,
            linear_units=3072,
            num_blocks=12,
            cnn_module_kernel=31,
        )
        self.ctc_lo = nn.Linear(768, odim)
        self._make_non_pad_mask = make_non_pad_mask
        self.odim = odim

    def encode(self, video: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """video: (B, 1, T, 88, 88) or (B, T, 88, 88). Returns (B, T, 768)."""
        if video.ndim == 4:
            video = video.unsqueeze(2)
        if video.ndim != 5:
            raise ValueError(f"expected 5D video, got {tuple(video.shape)}")
        # Frontend expects (B, T, C, H, W).
        xs = video.transpose(1, 2)
        feats = self.frontend(xs)
        feats = self.proj(feats)
        if lengths is None:
            lengths = torch.full((feats.size(0),), feats.size(1), dtype=torch.long, device=feats.device)
        mask = self._make_non_pad_mask(lengths).to(feats.device).unsqueeze(-2)
        enc, _ = self.encoder(feats, mask)
        return enc

    def log_probs(self, video: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        enc = self.encode(video, lengths)
        return torch.log_softmax(self.ctc_lo(enc), dim=-1)

    def forward(self, video: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.log_probs(video, lengths)


def remap_lrs3_state(ckpt: dict) -> dict[str, torch.Tensor]:
    """Map LRS3 E2E keys onto VisualCtc."""
    out: dict[str, torch.Tensor] = {}
    for key, value in ckpt.items():
        if key.startswith("encoder.frontend."):
            out["frontend." + key[len("encoder.frontend.") :]] = value
        elif key.startswith("encoder.embed.0."):
            out["proj." + key[len("encoder.embed.0.") :]] = value
        elif key.startswith("encoder.encoders.") or key.startswith("encoder.after_norm."):
            out["encoder." + key[len("encoder.") :]] = value
        elif key.startswith("ctc.ctc_lo."):
            out["ctc_lo." + key[len("ctc.ctc_lo.") :]] = value
    return out


def load_visual_ctc(
    ckpt_path: Path | None = None,
    device: torch.device | str | None = None,
) -> VisualCtc:
    path = Path(ckpt_path) if ckpt_path is not None else DEFAULT_CKPT
    if not path.is_file():
        raise FileNotFoundError(f"Auto-AVSR checkpoint missing: {path}")
    model = VisualCtc()
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    mapped = remap_lrs3_state(raw) if any(str(k).startswith("encoder.frontend.") for k in raw) else raw
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing:
        raise RuntimeError(f"checkpoint missing keys: {missing[:12]}")
    leftover = [k for k in unexpected if not str(k).startswith("decoder.")]
    if leftover:
        raise RuntimeError(f"checkpoint unexpected keys: {leftover[:12]}")
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    model.eval()
    return model


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TorchVsrEngine:
    """Same crop/normalize contract as OnnxVsrEngine, PyTorch CTC decode."""

    def __init__(
        self,
        settings: Settings | None = None,
        ckpt_path: Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else DEFAULT_CKPT
        self.device = device or pick_device()
        self.model: VisualCtc | None = None
        self._available = False
        self._try_load()

    @property
    def available(self) -> bool:
        return self._available

    def _try_load(self) -> None:
        if not self.ckpt_path.is_file():
            return
        try:
            self.model = load_visual_ctc(self.ckpt_path, self.device)
            self._available = True
        except Exception:
            self.model = None
            self._available = False

    def encode_window(self, mouth_frames_96: list[np.ndarray]) -> np.ndarray:
        if not mouth_frames_96:
            raise ValueError("encode_window needs at least one frame")
        max_t = max(1, int(self.settings.max_vsr_frames))
        frames = mouth_frames_96[-max_t:]
        crops = []
        for fr in frames:
            if fr.shape != (96, 96):
                raise ValueError("mouth frames must be 96x96 grayscale")
            crops.append(normalize_avsr(center_crop_88(fr)))
        stack = np.stack(crops, axis=0)
        return stack[np.newaxis, np.newaxis, :, :, :]

    def log_probs(self, video_tensor: np.ndarray) -> np.ndarray | None:
        if not self._available or self.model is None:
            return None
        x = torch.from_numpy(np.asarray(video_tensor, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            lp = self.model.log_probs(x)
        return lp[0].detach().cpu().numpy().astype(np.float32)

    def infer(self, video_tensor: np.ndarray, adapter=None) -> tuple[str, float]:
        log_probs = self.log_probs(video_tensor)
        if log_probs is None:
            return "", 0.0
        ids = greedy_ctc(log_probs)
        conf = float(np.exp(log_probs.max(axis=-1).mean())) if log_probs.size else 0.0
        text = ""
        tokens = self.settings.tokens_json
        if tokens.is_file():
            text = decode_avsr_tokens(ids, tokens)
        return text, min(1.0, conf)
