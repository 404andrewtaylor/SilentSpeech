from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

# GRID-style charset; CTC blank = 0, class k = VOCAB[k - 1]
VOCAB = " ABCDEFGHIJKLMNOPQRSTUVWXYZ'"
BLANK_IDX = 0
CHARS = VOCAB  # backwards-compatible alias


def char_to_index(c: str) -> int:
    c = c.upper()
    if c not in VOCAB:
        return VOCAB.index(" ") + 1
    return VOCAB.index(c) + 1


class LipCTC(nn.Module):
    """Lightweight 3D-CNN + BiLSTM CTC for user fine-tuning (88x88 grayscale)."""

    def __init__(self, num_classes: int = len(VOCAB) + 1) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(3, 5, 5), padding=(1, 2, 2)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=(3, 5, 5), padding=(1, 2, 2)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            nn.Conv3d(64, 96, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(96 * 22 * 22, 256, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T, H, W)
        b, _, t, h, w = x.shape
        z = self.cnn(x)
        _, c, t2, h2, w2 = z.shape
        z = z.permute(0, 2, 1, 3, 4).contiguous().view(b, t2, c * h2 * w2)
        if z.shape[1] != t:
            # Temporal pool or pad to match input length for CTC
            if z.shape[1] < t:
                pad = t - z.shape[1]
                z = torch.nn.functional.pad(z, (0, 0, 0, pad))
            else:
                z = z[:, :t, :]
        out, _ = self.lstm(z)
        return self.fc(out)  # (B, T, C)

    @staticmethod
    def load_checkpoint(path: Path, device: torch.device) -> LipCTC:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = LipCTC(num_classes=ckpt.get("num_classes", len(CHARS) + 1))
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        model.eval()
        return model