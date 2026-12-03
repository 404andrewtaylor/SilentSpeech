"""Fine-tune LipCTC from user recordings under data/user/."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from silentspeech.config import get_settings
from silentspeech.data.dataset import UserLipDataset, collate_ctc
from silentspeech.inference.decoder import beam_ctc, greedy_ctc
from silentspeech.models.lip_ctc import LipCTC, ids_to_text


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


def _normalize_text(s: str) -> str:
    return " ".join(s.upper().split())


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_error_rate(gold: str, pred: str) -> float:
    g = _normalize_text(gold).replace(" ", "")
    p = _normalize_text(pred).replace(" ", "")
    if not g:
        return 0.0 if not p else 1.0
    return _levenshtein(g, p) / len(g)


def related_to_label(gold: str, pred: str) -> bool:
    """Held-in decode is recognizably the prompt (not blank / E / TH prior)."""
    g = _normalize_text(gold)
    p = _normalize_text(pred)
    if not g or not p:
        return False
    if g == p:
        return True
    gw = list(dict.fromkeys(w for w in g.split() if len(w) >= 3))
    pw = set(w for w in p.split() if len(w) >= 3)
    if gw:
        hits = sum(1 for w in gw if w in pw)
        need = 2 if len(gw) >= 2 else 1
        if hits >= need:
            return True
    gs = g.replace(" ", "")
    ps = p.replace(" ", "")
    if len(ps) < 3:
        return False
    return char_error_rate(g, p) <= 0.5


def decode_sample(model: LipCTC, ds: UserLipDataset, idx: int, device: torch.device, beam_size: int = 0) -> str:
    x, _y, _n = ds[idx]
    vol = x.unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(vol)
        logp = F.log_softmax(logits, dim=-1)[0]
    ids = beam_ctc(logp, beam_size=beam_size) if beam_size and beam_size > 1 else greedy_ctc(logp)
    return ids_to_text(ids)


def decode_raw_frames(
    model: LipCTC,
    frames_96: list,
    device: torch.device,
    beam_size: int = 0,
) -> str:
    from silentspeech.inference.streaming import frames_to_tensor

    vol = frames_to_tensor(frames_96, device)
    with torch.no_grad():
        logits = model(vol)
        logp = F.log_softmax(logits, dim=-1)[0]
    ids = beam_ctc(logp, beam_size=beam_size) if beam_size and beam_size > 1 else greedy_ctc(logp)
    return ids_to_text(ids)


def eval_live_windows(
    model: LipCTC,
    ds: UserLipDataset,
    device: torch.device,
    *,
    window: int,
    stride: int,
    max_passages: int = 5,
    old_window: int = 50,
) -> dict[str, float]:
    """Decode full clips and live-style sliding windows (training-length T)."""
    from silentspeech.inference.streaming import resample_to_length, sliding_window_starts

    model.eval()
    rows: list[str] = []
    card_full = card_live = card_old = card_slide = 0
    card_n = 0
    slide_n = 0
    slide_ok = 0

    def _raw(idx: int) -> tuple[list, str]:
        path, gold = ds.samples[idx]
        arr = np.load(path)
        frames = [f.astype(np.uint8) for f in arr]
        return frames, gold

    indices = list(ds.card_indices) + list(ds.passage_indices[:max_passages])
    for idx in indices:
        frames, gold = _raw(idx)
        is_card = idx in ds.card_indices
        full = decode_sample(model, ds, idx, device)
        live = decode_raw_frames(model, resample_to_length(frames, window), device)
        tail50 = frames[-min(old_window, len(frames)) :]
        old = decode_raw_frames(model, resample_to_length(tail50, window), device)
        starts = sliding_window_starts(len(frames), window, stride)
        slide_preds: list[str] = []
        slide_hits = 0
        for s in starts:
            chunk = frames[s : s + window] if len(frames) > window else frames
            pred = decode_raw_frames(model, resample_to_length(chunk, window), device)
            slide_preds.append(pred)
            hit = related_to_label(gold, pred)
            slide_n += 1
            slide_ok += int(hit)
            slide_hits += int(hit)
        full_ok = related_to_label(gold, full)
        live_ok = related_to_label(gold, live)
        old_ok = related_to_label(gold, old)
        if is_card:
            card_n += 1
            card_full += int(full_ok)
            card_live += int(live_ok)
            card_old += int(old_ok)
            card_slide += int(slide_hits > 0)
        mark = "OK" if live_ok else "  "
        gshow = gold if len(gold) <= 48 else gold[:45] + "..."
        slide_show = slide_preds[:3]
        rows.append(
            f"  {mark} gold={gshow!r} full={full!r} live{window}={live!r} "
            f"old{old_window}->{window}={old!r} slide={slide_show!r} "
            f"({slide_hits}/{len(starts)} windows)"
        )
    print(
        f"live windows T={window} stride={stride} (old live was T={old_window}):",
        flush=True,
    )
    for line in rows:
        print(line, flush=True)
    print(
        f"  cards full {card_full}/{card_n}  live{window} {card_live}/{card_n}  "
        f"old{old_window}->{window} {card_old}/{card_n}  "
        f"any-slide-related {card_slide}/{card_n}  "
        f"window-hits {slide_ok}/{slide_n}",
        flush=True,
    )
    model.train()
    return {
        "card_n": float(card_n),
        "card_full": float(card_full),
        "card_live": float(card_live),
        "card_old_window": float(card_old),
        "card_slide": float(card_slide),
        "slide_hits": float(slide_ok),
        "slide_n": float(slide_n),
    }


def eval_held_in(
    model: LipCTC,
    ds: UserLipDataset,
    device: torch.device,
    *,
    beam_size: int = 0,
    max_passages: int = 12,
    print_all_cards: bool = True,
    score_all_passages: bool = False,
) -> dict[str, float]:
    model.eval()
    card_rel = 0
    card_n = 0
    card_cer = 0.0
    rows: list[str] = []
    for i in ds.card_indices:
        gold = ds.samples[i][1]
        pred = decode_sample(model, ds, i, device, beam_size=beam_size)
        card_n += 1
        ok = related_to_label(gold, pred)
        card_rel += int(ok)
        card_cer += char_error_rate(gold, pred)
        mark = "OK" if ok else "  "
        if print_all_cards:
            rows.append(f"  {mark} gold={gold!r:24} pred={pred!r}")
    pass_rel = 0
    pass_n = 0
    pass_ids = ds.passage_indices if score_all_passages else ds.passage_indices[:max_passages]
    pass_show = set(ds.passage_indices[:max_passages])
    for i in pass_ids:
        gold = ds.samples[i][1]
        pred = decode_sample(model, ds, i, device, beam_size=beam_size)
        pass_n += 1
        ok = related_to_label(gold, pred)
        pass_rel += int(ok)
        if i in pass_show:
            mark = "OK" if ok else "  "
            gshow = gold if len(gold) <= 56 else gold[:53] + "..."
            rows.append(f"  {mark} gold={gshow!r} pred={pred!r}")
    if rows:
        print("held-in decode:", flush=True)
        for line in rows:
            print(line, flush=True)
    card_frac = card_rel / max(1, card_n)
    pass_frac = pass_rel / max(1, pass_n)
    mean_cer = card_cer / max(1, card_n)
    scope = "all" if score_all_passages else f"first {pass_n}"
    print(
        f"  cards related {card_rel}/{card_n} ({card_frac:.0%}) cer={mean_cer:.2f}  "
        f"passages related {pass_rel}/{pass_n} ({pass_frac:.0%}, {scope})",
        flush=True,
    )
    model.train()
    return {
        "card_n": float(card_n),
        "card_related": float(card_rel),
        "card_cer": float(mean_cer),
        "passage_n": float(pass_n),
        "passage_related": float(pass_rel),
    }


def card_set_size(epoch_idx: int, card_epochs: int, n_cards: int) -> int:
    """Expanding viseme-card curriculum: 4 → 8 → 16 → all."""
    if n_cards <= 4 or card_epochs <= 0:
        return n_cards
    frac = epoch_idx / max(1, card_epochs)
    if frac < 0.25:
        return min(4, n_cards)
    if frac < 0.50:
        return min(8, n_cards)
    if frac < 0.75:
        return min(16, n_cards)
    return n_cards


def _repeats_for_k(k: int) -> int:
    if k <= 4:
        return 16
    if k <= 8:
        return 8
    if k <= 16:
        return 4
    return 2


def _make_subset_loader(ds: UserLipDataset, indices: list[int], batch_size: int) -> DataLoader:
    subset = Subset(ds, indices)
    k = max(1, len(subset))
    repeats = _repeats_for_k(k)
    n = max(k * repeats, k)
    sampler = torch.utils.data.RandomSampler(subset, replacement=True, num_samples=n)
    return DataLoader(subset, batch_size=min(batch_size, k), sampler=sampler, collate_fn=collate_ctc)


def _make_loader(ds: UserLipDataset, batch_size: int, *, card_only: bool) -> DataLoader:
    batch_size = min(batch_size, max(1, len(ds) if not card_only else max(1, ds.n_cards)))
    if card_only and ds.card_indices:
        return _make_subset_loader(ds, ds.card_indices, batch_size)
    if ds.n_cards and ds.n_passage:
        n_samples = max(len(ds), ds.n_cards * 8 + ds.n_passage)
        sampler = WeightedRandomSampler(ds.weights, num_samples=n_samples, replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, collate_fn=collate_ctc)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_ctc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune SilentSpeech LipCTC (no audio)")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true", help="Decode held-in training clips and exit")
    parser.add_argument(
        "--eval-windows",
        action="store_true",
        help="Also decode live-style sliding windows (training-length T) and exit with --eval-only",
    )
    parser.add_argument("--beam-size", type=int, default=0, help="Prefix beam width; 0 = greedy")
    parser.add_argument("--no-resume", action="store_true", help="Ignore an existing checkpoint")
    parser.add_argument("--resume-from", type=Path, default=None, help="Load weights from this checkpoint")
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="Freeze the 3D CNN; train LSTM+CTC head only (passage fine-tune)",
    )
    parser.add_argument(
        "--card-weight",
        type=float,
        default=None,
        help="Override viseme-card sampler weight (default 10). Lower to let passages dominate.",
    )
    parser.add_argument(
        "--protect-cards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refuse to overwrite the live checkpoint if card_related drops",
    )
    parser.add_argument(
        "--card-epochs",
        type=int,
        default=-1,
        help="Card-only curriculum epochs; -1 uses three-quarters of --epochs (min 40 when cards exist)",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    data_dir = args.data or settings.data_dir
    out_path = args.out or settings.user_checkpoint

    ds = UserLipDataset(data_dir)
    if args.card_weight is not None:
        for i in ds.card_indices:
            ds.weights[i] = float(args.card_weight)
        print(f"card sampler weight={args.card_weight}", flush=True)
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
    n_params = sum(p.numel() for p in model.parameters())
    print(f"n_params {n_params}", flush=True)

    if args.eval_only:
        if not out_path.is_file():
            print("No checkpoint at", out_path, file=sys.stderr)
            return 2
        try:
            model = LipCTC.load_checkpoint(out_path, device)
        except Exception as exc:
            print("failed to load", out_path, exc, file=sys.stderr)
            return 2
        eval_held_in(model, ds, device, beam_size=args.beam_size, max_passages=16, print_all_cards=True)
        if args.eval_windows:
            eval_live_windows(
                model,
                ds,
                device,
                window=settings.window_frames,
                stride=settings.stride_frames,
                max_passages=5,
            )
        return 0

    live_path = settings.user_checkpoint.resolve()
    resume_src = args.resume_from or (out_path if out_path.is_file() else None)
    resume = bool(resume_src) and resume_src.is_file() and not args.no_resume
    if out_path.is_file() and args.no_resume:
        try:
            prev = torch.load(out_path, map_location="cpu", weights_only=False)
            prev_rel = float(prev.get("card_related") or 0.0)
            if prev_rel >= 8:
                print(
                    f"refusing --no-resume; {out_path} already has card_related={prev_rel}",
                    flush=True,
                )
                resume = True
                resume_src = out_path
                args.no_resume = False
        except Exception:
            pass
    protect_min = float(ds.n_cards)
    if resume and resume_src is not None:
        try:
            loaded = LipCTC.load_checkpoint(resume_src, device)
            loaded.train()
            model = loaded
            print("resumed", resume_src, flush=True)
            try:
                prev = torch.load(resume_src, map_location="cpu", weights_only=False)
                protect_min = max(protect_min, float(prev.get("card_related") or 0.0))
            except Exception:
                pass
        except Exception as exc:
            print("not resuming", resume_src, f"({exc})", flush=True)

    if args.freeze_encoder:
        model.freeze_encoder()
        n_train_params = sum(p.numel() for p in model.trainable_parameters())
        print(f"froze visual encoder; trainable params {n_train_params}", flush=True)

    card_epochs = 0
    if ds.n_cards and not args.freeze_encoder:
        if args.card_epochs >= 0:
            card_epochs = min(args.epochs, args.card_epochs)
        else:
            card_epochs = min(args.epochs, max(40, (args.epochs * 3) // 4))
    elif args.card_epochs >= 0:
        card_epochs = min(args.epochs, args.card_epochs)
    print(f"curriculum card-only epochs={card_epochs} expanding 4-8-16-all then mixed lr={args.lr}", flush=True)
    mixed_loader = _make_loader(ds, args.batch_size, card_only=False)
    if ds.n_cards and ds.n_passage:
        print("sampler weighted (upsample 3-word cards vs passage)", flush=True)

    opt_params = model.trainable_parameters() if args.freeze_encoder else list(model.parameters())
    optimizer = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=0.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    best_path = out_path.with_name(out_path.stem + ".best" + out_path.suffix)
    best_related = -1.0

    def save(epochs_done: int, loss: float, metrics: dict[str, float] | None = None) -> None:
        nonlocal best_related
        rel = float((metrics or {}).get("card_related") or 0.0)
        writing_live = out_path.resolve() == live_path
        if args.protect_cards and writing_live and rel < protect_min:
            print(
                f"protect-cards: not writing live {out_path} (card_related={rel} < {protect_min})",
                flush=True,
            )
            return
        payload = {
            "state_dict": model.state_dict(),
            "num_classes": model.fc.out_features,
            "arch": "gap_lstm",
            "epochs": epochs_done,
            "train_loss": loss,
            "n_params": n_params,
            "n_trainable": len(ds),
            "n_cards": ds.n_cards,
            "n_passage": ds.n_passage,
            "freeze_encoder": bool(args.freeze_encoder),
        }
        if metrics:
            payload.update(metrics)
        torch.save(payload, out_path)
        print("Saved", out_path, f"epochs={epochs_done}", flush=True)
        if rel > best_related:
            best_related = rel
            torch.save(payload, best_path)
            print("Saved best", best_path, f"card_related={rel}", flush=True)

    last_loss = 0.0
    last_metrics: dict[str, float] = {}
    prev_k = 0
    for ep in range(args.epochs):
        card_only = ep < card_epochs
        if card_only and ds.card_indices:
            k = card_set_size(ep, card_epochs, ds.n_cards)
            active = ds.card_indices[:k]
            loader = _make_subset_loader(ds, active, args.batch_size)
            if k != prev_k:
                golds = [ds.samples[i][1] for i in active]
                print(f"active cards k={k}: {golds}", flush=True)
                prev_k = k
            phase = f"cards k={k}"
        else:
            loader = mixed_loader
            phase = "mixed"
        if args.freeze_encoder:
            lr_now = args.lr
        else:
            lr_now = args.lr if card_only else args.lr / 3.0
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        last_loss = train_epoch(model, loader, optimizer, device)
        print(f"epoch {ep + 1}/{args.epochs} phase={phase} loss={last_loss:.4f}", flush=True)
        milestone = ep == 0 or ep + 1 == args.epochs or (ep + 1) % 5 == 0
        last_metrics = eval_held_in(
            model,
            ds,
            device,
            beam_size=0,
            max_passages=4,
            print_all_cards=milestone,
            score_all_passages=ep + 1 == args.epochs,
        )
        save(ep + 1, last_loss, last_metrics)
        rel_now = float(last_metrics.get("card_related") or 0.0)
        if args.protect_cards and args.freeze_encoder and rel_now < protect_min:
            print(
                f"protect-cards: stopping freeze-encoder run; "
                f"card_related={rel_now} < {protect_min}",
                flush=True,
            )
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
