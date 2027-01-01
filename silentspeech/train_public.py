"""Fine-tune Auto-AVSR visual CTC on public GRID/CREMA-D/RAVDESS train splits."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from silentspeech.cache_crops import load_cached
from silentspeech.config import get_settings
from silentspeech.inference.decoder import encode_avsr_text, greedy_ctc, decode_avsr_tokens
from silentspeech.inference.torch_vsr import DEFAULT_CKPT, load_visual_ctc, pick_device
from silentspeech.metrics import corpus_wer
from silentspeech.splits import split_cremad, split_grid_s1_train, split_grid_s2, split_ravdess
from silentspeech.train import ctc_loss
from silentspeech.vision.roi import center_crop_88, normalize_avsr

OUT_DIR = Path("models/user")


def _video_tensor(crops: list[np.ndarray]) -> torch.Tensor:
    frames = []
    for crop in crops:
        arr = np.asarray(crop)
        if arr.shape != (96, 96):
            raise ValueError(f"expected 96x96 crop, got {arr.shape}")
        frames.append(normalize_avsr(center_crop_88(arr)))
    stack = np.stack(frames, axis=0)
    return torch.from_numpy(stack[np.newaxis, np.newaxis, :, :, :].astype(np.float32))


def _collect(kind: str, rows: list[tuple[str, str, Path]]) -> list[tuple[str, str, str]]:
    out = []
    missing = 0
    for sid, gold, _path in rows:
        cached = load_cached(kind, sid)
        if cached is None:
            missing += 1
            continue
        out.append((kind, sid, gold))
    if missing:
        print(f"{kind}: missing cache {missing}/{len(rows)}", flush=True)
    return out


def _eval_cached(model, items: list[tuple[str, str, str]], tokens: Path, device, limit: int = 0) -> dict:
    model.eval()
    golds: list[str] = []
    preds: list[str] = []
    use = items[:limit] if limit else items
    for kind, sid, gold in use:
        cached = load_cached(kind, sid)
        if cached is None:
            continue
        crops, _ = cached
        video = _video_tensor(crops).to(device)
        with torch.no_grad():
            lp = model.log_probs(video)[0].detach().cpu().numpy()
        pred = decode_avsr_tokens(greedy_ctc(lp), tokens)
        golds.append(gold)
        preds.append(pred)
    return {
        "n": len(golds),
        "wer": corpus_wer(golds, preds) if golds else 1.0,
        "rows": list(zip(golds, preds)),
    }


def _set_trainable(model, *, freeze_frontend: bool) -> None:
    for p in model.parameters():
        p.requires_grad = True
    if freeze_frontend:
        for p in model.frontend.parameters():
            p.requires_grad = False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Auto-AVSR CTC on public train splits")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=OUT_DIR / "vsr_public.pt")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument(
        "--grid-s1-train",
        action="store_true",
        help="GRID s1 clips excluding the union of random-40 seeds 0-9",
    )
    parser.add_argument("--cremad", action="store_true")
    parser.add_argument("--ravdess", action="store_true")
    parser.add_argument("--mix", action="store_true", help="GRID s2 + CREMA-D train actors + RAVDESS actor 01")
    parser.add_argument("--cremad-repeat", type=int, default=1, help="Oversample CREMA-D train clips")
    parser.add_argument("--ravdess-repeat", type=int, default=1, help="Oversample RAVDESS train clips")
    parser.add_argument("--freeze-frontend", action="store_true")
    parser.add_argument("--max-train", type=int, default=0, help="Cap train clips (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-every", type=int, default=1)
    args = parser.parse_args(argv)
    if args.mix:
        args.grid = args.cremad = args.ravdess = True
    if not any([args.grid, args.grid_s1_train, args.cremad, args.ravdess]):
        args.mix = True
        args.grid = args.cremad = args.ravdess = True

    settings = get_settings()
    tokens = settings.tokens_json
    if not tokens.is_file():
        print("tokens.json missing", file=sys.stderr)
        return 2

    items: list[tuple[str, str, str]] = []
    val_items: list[tuple[str, str, str]] = []
    if args.grid:
        train, val = split_grid_s2()
        items.extend(_collect("grid_s2", train))
        val_items.extend(_collect("grid_s2", val))
    if args.grid_s1_train:
        items.extend(_collect("grid_s1_train", split_grid_s1_train()))
    if args.cremad:
        train, _held = split_cremad()
        cremad_items = _collect("cremad", train)
        for _ in range(max(1, args.cremad_repeat)):
            items.extend(cremad_items)
        # Val uses train-split actors only. Held-out CREMA-D actors stay unseen.
        val_items.extend(_collect("cremad", train[:24]))
    if args.ravdess:
        train, _held = split_ravdess()
        rav_items = _collect("ravdess", train)
        for _ in range(max(1, args.ravdess_repeat)):
            items.extend(rav_items)
        val_items.extend(_collect("ravdess", train[:12]))
    if not items:
        print("no cached train clips; run python -m silentspeech.cache_crops", file=sys.stderr)
        return 2
    rng = random.Random(args.seed)
    rng.shuffle(items)
    if args.max_train:
        items = items[: args.max_train]

    device = pick_device()
    print(f"device={device} train={len(items)} val={len(val_items)} freeze_frontend={args.freeze_frontend}", flush=True)
    model = load_visual_ctc(args.ckpt, device)
    _set_trainable(model, freeze_frontend=args.freeze_frontend)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    best_wer = 1e9
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_frontend:
            model.frontend.eval()
        rng.shuffle(items)
        total = 0.0
        n_ok = 0
        skipped = 0
        for kind, sid, gold in items:
            cached = load_cached(kind, sid)
            if cached is None:
                skipped += 1
                continue
            crops, _ = cached
            ids = encode_avsr_text(gold, tokens)
            if not ids or len(crops) < len(ids):
                skipped += 1
                continue
            video = _video_tensor(crops).to(device)
            log_probs = model.log_probs(video)  # (1, T, C)
            if log_probs.size(1) < len(ids):
                skipped += 1
                continue
            lp = log_probs.permute(1, 0, 2)  # (T, 1, C)
            targets = torch.tensor(ids, dtype=torch.long)
            loss = ctc_loss(
                lp,
                targets,
                torch.tensor([lp.size(0)], dtype=torch.long),
                torch.tensor([len(ids)], dtype=torch.long),
            )
            if not torch.isfinite(loss):
                skipped += 1
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            total += float(loss.item())
            n_ok += 1
            if n_ok % 50 == 0:
                print(f"epoch {epoch} step {n_ok}/{len(items)} loss={total / n_ok:.4f}", flush=True)
        train_loss = total / max(1, n_ok)
        val = _eval_cached(model, val_items, tokens, device) if (epoch % args.val_every == 0 and val_items) else {"n": 0, "wer": None}
        print(
            f"epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} n={n_ok} skip={skipped} "
            f"val_n={val.get('n')} val_wer={val.get('wer')}",
            flush=True,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_wer": val.get("wer"), "val_n": val.get("n")})
        ckpt = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "arch": "visual_ctc",
            "epoch": epoch,
            "train_loss": train_loss,
            "val_wer": val.get("wer"),
            "freeze_frontend": bool(args.freeze_frontend),
            "grid": bool(args.grid),
            "cremad": bool(args.cremad),
            "ravdess": bool(args.ravdess),
            "grid_s1_train": bool(args.grid_s1_train),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = args.out.with_suffix(args.out.suffix + ".tmp")
        torch.save(ckpt, tmp_path)
        tmp_path.replace(args.out)
        val_wer = val.get("wer")
        if val_wer is not None and val_wer < best_wer:
            best_wer = float(val_wer)
            best_path = args.out.with_suffix(".best.pt")
            tmp_best = best_path.with_suffix(best_path.suffix + ".tmp")
            torch.save(ckpt, tmp_best)
            tmp_best.replace(best_path)
            print(f"saved best {best_path} val_wer={best_wer:.3f}", flush=True)

    meta = {
        "out": str(args.out),
        "history": history,
        "best_val_wer": None if best_wer > 1e8 else best_wer,
        "train_n": len(items),
        "note": "Eval GRID s1 random-40 and CREMA-D held-out actors are not in this train loop.",
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
