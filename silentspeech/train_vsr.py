"""LoRA last-layer adapter on frozen Auto-AVSR ONNX log-probs.

Live stays on pretrained weights unless the adapter scores at least as many
related passages as the frozen encoder. The GAP-LSTM card checkpoint is not used.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from silentspeech.config import get_settings
from silentspeech.data.dataset import UserLipDataset
from silentspeech.eval_vsr import eval_passages
from silentspeech.inference.decoder import encode_avsr_text
from silentspeech.inference.onnx_vsr import OnnxVsrEngine
from silentspeech.inference.vsr_adapter import CtcLoraAdapter, save_adapter
from silentspeech.train import ctc_loss


class CachedLogProbDataset(Dataset):
    def __init__(self, log_probs: list[np.ndarray], targets: list[list[int]]) -> None:
        self.log_probs = log_probs
        self.targets = targets

    def __len__(self) -> int:
        return len(self.log_probs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        lp = torch.from_numpy(self.log_probs[idx])
        y = torch.tensor(self.targets[idx], dtype=torch.long)
        return lp, y, lp.shape[0], y.numel()


def _collate(batch):
    lps, ys, in_lens, tgt_lens = zip(*batch)
    t_max = max(in_lens)
    c = lps[0].shape[-1]
    padded = torch.zeros(len(lps), t_max, c)
    for i, lp in enumerate(lps):
        padded[i, : lp.shape[0]] = lp
    targets = torch.cat(ys)
    return (
        padded,
        targets,
        torch.tensor(in_lens, dtype=torch.long),
        torch.tensor(tgt_lens, dtype=torch.long),
    )


def _cache_log_probs(
    engine: OnnxVsrEngine,
    ds: UserLipDataset,
    tokens: Path,
) -> tuple[list[np.ndarray], list[list[int]]]:
    log_probs: list[np.ndarray] = []
    targets: list[list[int]] = []
    skipped = 0
    for crops_path, text in ds.samples:
        arr = np.load(crops_path)
        frames = [f.astype(np.uint8) for f in arr]
        ids = encode_avsr_text(text, tokens)
        if not ids or len(frames) < len(ids):
            skipped += 1
            continue
        vid = engine.encode_window(frames)
        lp = engine.log_probs(vid)
        if lp is None or lp.shape[0] < len(ids):
            skipped += 1
            continue
        log_probs.append(lp)
        targets.append(ids)
    print(f"cached {len(log_probs)} clips for adapter (skipped {skipped})", flush=True)
    return log_probs, targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LoRA adapter on frozen Auto-AVSR ONNX")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--eval-n", type=int, default=12)
    args = parser.parse_args(argv)
    settings = get_settings()
    data_dir = args.data or settings.data_dir
    out_path = args.out or settings.vsr_adapter

    engine = OnnxVsrEngine(settings)
    if not engine.available:
        print("pretrained ONNX VSR missing; run make download-model", file=sys.stderr)
        return 2
    tokens = settings.tokens_json
    if not tokens.is_file():
        print("tokens.json missing", file=sys.stderr)
        return 2

    ds = UserLipDataset(data_dir)
    print(f"trainable {len(ds)} (cards={ds.n_cards} passage={ds.n_passage})", flush=True)
    if len(ds) == 0:
        print("No training samples in", data_dir, file=sys.stderr)
        return 2

    baseline = eval_passages(args.eval_n, data_dir, use_adapter=False)
    base_rel = int(baseline.get("related") or 0)
    print(f"pretrained related {base_rel}/{baseline.get('n')}", flush=True)

    log_probs, targets = _cache_log_probs(engine, ds, tokens)
    if not log_probs:
        print("no cacheable clips", file=sys.stderr)
        return 2

    device = torch.device("cpu")
    adapter = CtcLoraAdapter(n_classes=log_probs[0].shape[-1], rank=args.rank).to(device)
    cached = CachedLogProbDataset(log_probs, targets)
    loader = DataLoader(
        cached,
        batch_size=min(args.batch_size, len(cached)),
        shuffle=True,
        collate_fn=_collate,
    )
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.0)

    last_loss = 0.0
    for ep in range(args.epochs):
        adapter.train()
        total = 0.0
        n_ok = 0
        for lp, y, in_lens, tgt_lens in loader:
            lp = lp.to(device)
            adapted = adapter(lp)
            logp = F.log_softmax(adapted, dim=-1).permute(1, 0, 2)
            loss = ctc_loss(logp, y.to(device), in_lens.to(device), tgt_lens.to(device))
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5.0)
            opt.step()
            total += float(loss.item())
            n_ok += 1
        last_loss = total / max(1, n_ok)
        print(f"epoch {ep + 1}/{args.epochs} loss={last_loss:.4f}", flush=True)

    adapter.eval()
    save_adapter(
        adapter,
        out_path,
        use_live=False,
        extra={"train_loss": last_loss, "pretrained_related": base_rel},
    )
    adapted_eval = eval_passages(args.eval_n, data_dir, use_adapter=True, adapter_path=out_path)
    ad_rel = int(adapted_eval.get("related") or 0)
    use_live = ad_rel >= base_rel and ad_rel > 0
    save_adapter(
        adapter,
        out_path,
        use_live=use_live,
        extra={
            "train_loss": last_loss,
            "pretrained_related": base_rel,
            "adapter_related": ad_rel,
            "eval_n": int(adapted_eval.get("n") or 0),
        },
    )
    print(
        f"adapter related {ad_rel}/{adapted_eval.get('n')} "
        f"pretrained {base_rel}/{baseline.get('n')} use_live={use_live}",
        flush=True,
    )
    if not use_live:
        print("keeping pretrained ONNX as live; adapter stored separately", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
