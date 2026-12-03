from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from silentspeech.data.recording import MIN_MOUTH_FRAMES
from silentspeech.models.lip_ctc import char_to_index
from silentspeech.vision.roi import center_crop_88, normalize_avsr


def ctc_label_ids(text: str) -> list[int]:
    return [char_to_index(c) for c in text if c.isalpha() or c == " "]


def sample_skip_reason(meta: dict, crops_path: Path) -> str | None:
    """Return a skip code for unusable clips. Prompt text is kept as the label."""
    if meta.get("exclude") or meta.get("bad"):
        return "exclude_or_bad"
    transcript = (meta.get("transcript") or "").strip()
    if not transcript:
        return "empty_transcript"
    if not crops_path.is_file():
        return "missing_crops"
    try:
        arr = np.load(crops_path, mmap_mode="r")
    except (OSError, ValueError):
        return "empty_crops"
    if arr.size == 0 or arr.ndim < 1 or int(arr.shape[0]) == 0:
        return "empty_crops"
    t = int(arr.shape[0])
    if t < MIN_MOUTH_FRAMES:
        return "tiny_n_frames"
    face_frac = meta.get("face_ok_frac")
    if face_frac is not None and float(face_frac) < 0.5:
        return "face_lost_majority"
    mouth_frac = meta.get("mouth_ok_frac")
    if mouth_frac is not None and float(mouth_frac) < 0.5:
        return "too_few_mouth_frames"
    labels = ctc_label_ids(transcript.upper())
    if not labels:
        return "empty_transcript"
    if t < len(labels):
        return "ctc_len_mismatch"
    if int(np.max(arr)) == 0:
        return "empty_crops"
    return None


def is_passage_meta(meta: dict) -> bool:
    return bool(meta.get("passage_id") or meta.get("passage_session"))


def _sample_weight(meta: dict, transcript: str) -> float:
    """Upsample short viseme cards — CTC learns short alignments first."""
    del transcript
    if is_passage_meta(meta):
        return 1.0
    return 10.0


class UserLipDataset(Dataset):
    """Loads samples from data/user/<id>/metadata.json + mouth_crops.npy."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.samples: list[tuple[Path, str]] = []
        self.weights: list[float] = []
        self.skipped: list[tuple[str, str]] = []
        self.n_cards = 0
        self.n_passage = 0
        self.card_indices: list[int] = []
        self.passage_indices: list[int] = []
        if root.is_dir():
            for meta in sorted(root.glob("*/metadata.json")):
                data = json.loads(meta.read_text())
                crops = meta.parent / "mouth_crops.npy"
                reason = sample_skip_reason(data, crops)
                sid = str(data.get("id") or meta.parent.name)
                if reason:
                    self.skipped.append((sid, reason))
                    continue
                transcript = data.get("transcript", "").strip()
                idx = len(self.samples)
                self.samples.append((crops, transcript.upper()))
                self.weights.append(_sample_weight(data, transcript))
                if is_passage_meta(data):
                    self.n_passage += 1
                    self.passage_indices.append(idx)
                else:
                    self.n_cards += 1
                    self.card_indices.append(idx)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        crops_path, text = self.samples[idx]
        arr = np.load(crops_path)  # (T, 96, 96) uint8
        frames = [normalize_avsr(center_crop_88(f.astype(np.uint8))) for f in arr]
        vol = np.stack(frames, axis=0)
        x = torch.from_numpy(vol).float()
        labels = ctc_label_ids(text)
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
