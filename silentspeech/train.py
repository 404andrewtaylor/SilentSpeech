"""Fine-tune LipCTC from user recordings under data/user/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from silentspeech.config import get_settings
from silentspeech.data.dataset import UserLipDataset, collate_ctc
from silentspeech.models.lip_ctc import LipCTC


def train_epoch(
    model: LipCTC,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total = 0.0
    count = 0
    for batch in loader:
        x, targets, input_lens, target_lens = batch
        x = x.to(device)
        targets = targets.to(device)
        input_lens = input_lens.to(device)
        target_lens = target_lens.to(device)
        logits = model(x)
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
        loss = F.ctc_loss(log_probs, targets, input_lens, target_lens, blank=0, zero_infinity=True)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += float(loss.item())
        count += 1
    return total / max(1, count)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune SilentSpeech LipCTC (no audio)")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    settings = get_settings()
    data_dir = args.data or settings.data_dir
    out_path = args.out or settings.user_checkpoint

    ds = UserLipDataset(data_dir)
    if len(ds) == 0:
        print(
            "No training samples in",
            data_dir,
            "- record silent prompts in the UI first.",
            file=sys.stderr,
        )
        return 2

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = LipCTC().to(device)
    if out_path.is_file():
        try:
            model = LipCTC.load_checkpoint(out_path, device)
        except Exception:
            pass

    loader = DataLoader(
        ds,
        batch_size=min(args.batch_size, len(ds)),
        shuffle=True,
        collate_fn=collate_ctc,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for ep in range(args.epochs):
        loss = train_epoch(model, loader, optimizer, device)
        print(f"epoch {ep + 1}/{args.epochs} loss={loss:.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "num_classes": model.fc.out_features, "epochs": args.epochs},
        out_path,
    )
    print("Saved", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())