"""Fine-tune LipCTC from user recordings under data/user/."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from silentspeech.config import get_settings
from silentspeech.data.dataset import UserLipDataset, collate_ctc
from silentspeech.models.lip_ctc import LipCTC


def ctc_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lens: torch.Tensor,
    target_lens: torch.Tensor,
) -> torch.Tensor:
    """CTC on the working device; MPS often lacks aten::ctc_loss."""
    kwargs = dict(blank=0, zero_infinity=True)
    try:
        return F.ctc_loss(log_probs, targets, input_lens, target_lens, **kwargs)
    except (NotImplementedError, RuntimeError):
        return F.ctc_loss(
            log_probs.float().cpu(),
            targets.cpu(),
            input_lens.cpu(),
            target_lens.cpu(),
            **kwargs,
        )


def train_epoch(
    model: LipCTC,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total = 0.0
    count = 0
    skipped_len = 0
    for batch in loader:
        x, targets, input_lens, target_lens = batch
        if bool((input_lens < target_lens).any()):
            skipped_len += 1
            continue
        x = x.to(device)
        targets = targets.to(device)
        input_lens = input_lens.to(device)
        target_lens = target_lens.to(device)
        logits = model(x)
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
        loss = ctc_loss(log_probs, targets, input_lens, target_lens)
        if not torch.isfinite(loss):
            skipped_len += 1
            continue
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += float(loss.item())
        count += 1
        del logits, log_probs, loss
    if skipped_len:
        print(f"  skipped {skipped_len} length-mismatched or non-finite batches", flush=True)
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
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
    skip_counts = Counter(reason for _, reason in ds.skipped)
    print(
        f"trainable {len(ds)} (cards={ds.n_cards} passage={ds.n_passage}) skipped={dict(skip_counts)}",
        flush=True,
    )
    if len(ds) == 0:
        print(
            "No training samples in",
            data_dir,
            "- record silent prompts in the UI first.",
            file=sys.stderr,
        )
        return 2

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device {device}", flush=True)
    model = LipCTC().to(device)
    if out_path.is_file():
        try:
            model = LipCTC.load_checkpoint(out_path, device)
            model.train()
            print("resumed", out_path, flush=True)
        except Exception:
            pass

    batch_size = min(args.batch_size, len(ds))
    if ds.n_cards and ds.n_passage:
        sampler = WeightedRandomSampler(ds.weights, num_samples=len(ds), replacement=True)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=collate_ctc,
        )
        print("sampler weighted (downweight 3-word cards vs passage)", flush=True)
    else:
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_ctc,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def save(epochs_done: int, loss: float) -> None:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "num_classes": model.fc.out_features,
                "epochs": epochs_done,
                "train_loss": loss,
                "n_trainable": len(ds),
                "n_cards": ds.n_cards,
                "n_passage": ds.n_passage,
            },
            out_path,
        )
        print("Saved", out_path, f"epochs={epochs_done}", flush=True)

    last_loss = 0.0
    for ep in range(args.epochs):
        last_loss = train_epoch(model, loader, optimizer, device)
        print(f"epoch {ep + 1}/{args.epochs} loss={last_loss:.4f}", flush=True)
        save(ep + 1, last_loss)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
