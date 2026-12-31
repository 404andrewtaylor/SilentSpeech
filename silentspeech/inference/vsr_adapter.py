"""Last-layer LoRA on frozen Auto-AVSR CTC log-probs.

The int8 ONNX graph is the live encoder. This adapter is a rank-r residual
on the 5049-d CTC space. Identity at init (A=0). Stored separately; live
applies it only when `use_live` is true in the sidecar metadata.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from silentspeech.inference.decoder import decode_avsr_tokens, greedy_ctc


class CtcLoraAdapter(nn.Module):
    def __init__(self, n_classes: int = 5049, rank: int = 16) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.rank = rank
        self.A = nn.Parameter(torch.zeros(n_classes, rank))
        self.B = nn.Parameter(0.01 * torch.randn(rank, n_classes))

    def forward(self, log_probs: torch.Tensor) -> torch.Tensor:
        residual = log_probs @ self.A @ self.B
        return log_probs + residual


def adapter_meta_path(adapter_pt: Path) -> Path:
    return adapter_pt.with_suffix(".json")


def load_adapter_meta(adapter_pt: Path) -> dict:
    meta = adapter_meta_path(adapter_pt)
    if not meta.is_file():
        return {}
    try:
        return json.loads(meta.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def adapter_use_live(adapter_pt: Path) -> bool:
    meta = load_adapter_meta(adapter_pt)
    if not meta.get("use_live"):
        return False
    # Adapters trained on the old unaligned 96x96 crop must not run on AVSR patches.
    return meta.get("crop") == "avsr_aligned"


def save_adapter(
    adapter: CtcLoraAdapter,
    path: Path,
    *,
    use_live: bool,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": adapter.state_dict(),
        "n_classes": adapter.n_classes,
        "rank": adapter.rank,
        "arch": "onnx_ctc_lora",
        "use_live": bool(use_live),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    meta = {
        "arch": "onnx_ctc_lora",
        "use_live": bool(use_live),
        "rank": adapter.rank,
        "n_classes": adapter.n_classes,
    }
    if extra:
        for k, v in extra.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                meta[k] = v
    adapter_meta_path(path).write_text(json.dumps(meta, indent=2) + "\n")


def load_adapter(path: Path, device: torch.device | None = None) -> CtcLoraAdapter:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    adapter = CtcLoraAdapter(
        n_classes=int(ckpt.get("n_classes", 5049)),
        rank=int(ckpt.get("rank", 16)),
    )
    adapter.load_state_dict(ckpt["state_dict"])
    if device is not None:
        adapter.to(device)
    adapter.eval()
    return adapter


def apply_adapter_numpy(log_probs: np.ndarray, adapter: CtcLoraAdapter) -> np.ndarray:
    device = next(adapter.parameters()).device
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(log_probs, dtype=np.float32)).to(device)
        y = adapter(x)
    return y.detach().cpu().numpy()


def decode_adapted(
    log_probs: np.ndarray,
    tokens_path: Path,
    adapter: CtcLoraAdapter | None = None,
) -> tuple[str, float]:
    arr = np.asarray(log_probs, dtype=np.float32)
    if adapter is not None:
        arr = apply_adapter_numpy(arr, adapter)
    ids = greedy_ctc(arr)
    conf = float(np.exp(arr.max(axis=-1).mean())) if arr.size else 0.0
    text = decode_avsr_tokens(ids, tokens_path) if tokens_path.is_file() else ""
    return text, min(1.0, conf)
