from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# GRID-style charset; CTC blank = 0, class k = VOCAB[k - 1]
VOCAB = " ABCDEFGHIJKLMNOPQRSTUVWXYZ'"
BLANK_IDX = 0
CHARS = VOCAB  # backwards-compatible alias
FEAT_DIM = 128
LSTM_HIDDEN = 256


def char_to_index(c: str) -> int:
    c = c.upper()
    if c not in VOCAB:
        return VOCAB.index(" ") + 1
    return VOCAB.index(c) + 1


def ids_to_text(ids: list[int]) -> str:
    chars = []
    for i in ids:
        if 0 < i <= len(VOCAB):
            chars.append(VOCAB[i - 1])
    return "".join(chars).strip()


def _conv_block(cin: int, cout: int, kernel: tuple[int, int, int], padding: tuple[int, int, int]) -> nn.Sequential:
    groups = 8 if cout % 8 == 0 else 1
    return nn.Sequential(
        nn.Conv3d(cin, cout, kernel_size=kernel, padding=padding),
        nn.GroupNorm(groups, cout),
        nn.ReLU(inplace=True),
    )


class LipCTC(nn.Module):
    """3D-CNN + BiLSTM CTC for user fine-tuning (88x88 grayscale).

    Spatial global-average-pool to `FEAT_DIM` per frame so the LSTM is ~2M
    params, not ~97M on a flattened 22x22 map (that size stuck in the CTC
    all-blank / 'TH' length-prior).
    """

    def __init__(self, num_classes: int = len(VOCAB) + 1) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            _conv_block(1, 32, (3, 5, 5), (1, 2, 2)),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            _conv_block(32, 64, (3, 5, 5), (1, 2, 2)),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            _conv_block(64, 96, (3, 3, 3), (1, 1, 1)),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            _conv_block(96, FEAT_DIM, (3, 3, 3), (1, 1, 1)),
        )
        self.lstm = nn.LSTM(
            FEAT_DIM,
            LSTM_HIDDEN,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )
        self.fc = nn.Linear(LSTM_HIDDEN * 2, num_classes)
        self._init_ctc_head()

    def freeze_encoder(self) -> None:
        """Stop gradients in the 3D CNN; train LSTM+CTC head only."""
        for p in self.cnn.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _init_ctc_head(self) -> None:
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0.0)
        # Blank=0 is the CTC all-blank attractor; start below other classes.
        self.fc.bias.data[BLANK_IDX] = -2.0
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                n = param.size(0)
                # Forget-gate bias (second of i,f,g,o).
                param.data[n // 4 : n // 2].fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T, H, W)
        b, _, t, h, w = x.shape
        z = self.cnn(x)
        z = z.mean(dim=(-2, -1))  # (B, C, T) spatial GAP; time preserved
        z = z.permute(0, 2, 1).contiguous()
        if z.shape[1] != t:
            if z.shape[1] < t:
                z = F.pad(z, (0, 0, 0, t - z.shape[1]))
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
