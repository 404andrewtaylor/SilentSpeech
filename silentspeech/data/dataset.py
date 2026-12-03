from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from silentspeech.models.lip_ctc import char_to_index
from silentspeech.vision.roi import center_crop_88, normalize_avsr


class UserLipDataset(Dataset):
    """Loads samples from data/user/<id>/metadata.json + mouth_crops.npy."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.samples: list[tuple[Path, str]] = []
        if root.is_dir():
            for meta in sorted(root.glob("*/metadata.json")):
                data = json.loads(meta.read_text())
                if data.get("exclude") or data.get("bad"):
                    continue
                transcript = data.get("transcript", "").strip()
                crops = meta.parent / "mouth_crops.npy"
                if crops.is_file() and transcript:
                    self.samples.append((crops, transcript.upper()))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        crops_path, text = self.samples[idx]
        arr = np.load(crops_path)  # (T, 96, 96) uint8
        frames = [normalize_avsr(center_crop_88(f.astype(np.uint8))) for f in arr]
        vol = np.stack(frames, axis=0)
        x = torch.from_numpy(vol).float()
        labels = [char_to_index(c) for c in text if c.isalpha() or c == " "]
        y = torch.tensor(labels, dtype=torch.long)
        return x, y, len(labels)


def collate_ctc(batch):
    """Pad variable-length sequences for CTC."""
    xs, ys, lens = zip(*batch)
    t_max = max(x.shape[0] for x in xs)
    h, w = xs[0].shape[-2], xs[0].shape[-1]
    b = len(xs)
    padded = torch.zeros(b, 1, t_max, h, w)
    for i, x in enumerate(xs):
        t = x.shape[0]
        padded[i, 0, :t] = x
    targets = torch.cat(ys)
    target_lens = torch.tensor(lens, dtype=torch.long)
    input_lens = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    return padded, targets, input_lens, target_lens