"""Offline visual speech eval on public GRID clips (WER/CER)."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

from silentspeech.config import get_settings
from silentspeech.inference.engine import load_vsr_engine
from silentspeech.metrics import cer, corpus_cer, corpus_wer, wer
from silentspeech.vision.align import align_clip_96
from silentspeech.vision.landmarks import FaceLandmarkRunner
from silentspeech.vision.roi import crop_mouth_gray, stable_lower_face_roi


def transcript_from_align(path: Path) -> str:
    words: list[str] = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        word = parts[2].strip().lower()
        if word in {"sil", "sp", ""}:
            continue
        words.append(word)
    return " ".join(words)


def _grid_video_candidates(root: Path, *, prefer_hq: bool = True) -> dict[str, Path]:
    """Map clip stem to video path. High-quality 720x576 overrides VCD 360x288."""
    by_stem: dict[str, Path] = {}
    search_dirs = []
    vcd = root / "video"
    if vcd.is_dir():
        search_dirs.append(vcd)
    if prefer_hq:
        for hq_name in ("video_hq", "hq_extract"):
            hq = root / hq_name
            if hq.is_dir():
                search_dirs.append(hq)
    videos: list[Path] = []
    if search_dirs:
        for folder in search_dirs:
            videos.extend(sorted(folder.rglob("*.mpg")))
    else:
        videos = sorted(p for p in root.rglob("*.mpg") if "video_hq" not in p.parts and "hq_extract" not in p.parts)
    hq_rank = {"video_hq": 2, "hq_extract": 2, "video": 1}
    ranked: dict[str, tuple[int, Path]] = {}
    for vid in videos:
        rank = 0
        for part in vid.parts:
            rank = max(rank, hq_rank.get(part, 0))
        if not prefer_hq:
            rank = 0
        prev = ranked.get(vid.stem)
        if prev is None or rank >= prev[0]:
            ranked[vid.stem] = (rank, vid)
            by_stem[vid.stem] = vid
    return by_stem


def list_grid_clips(root: Path, *, prefer_hq: bool = True) -> list[tuple[str, str, Path]]:
    rows: list[tuple[str, str, Path]] = []
    videos = _grid_video_candidates(root, prefer_hq=prefer_hq)
    aligns = {p.stem: p for p in root.rglob("*.align")}
    for stem in sorted(videos):
        vid = videos[stem]
        align = aligns.get(stem)
        if align is None:
            continue
        gold = transcript_from_align(align)
        if not gold:
            continue
        rows.append((stem, gold, vid))
    return rows


def select_clips(
    rows: list[tuple[str, str, Path]],
    n: int,
    *,
    sample: str = "random",
    seed: int = 0,
) -> list[tuple[str, str, Path]]:
    """Pick eval clips. Default is a seeded random subset, not the first-n files."""
    if not rows:
        return []
    if n <= 0 or n >= len(rows):
        chosen = list(rows)
    elif sample == "first":
        chosen = rows[:n]
    else:
        rng = random.Random(int(seed))
        idx = sorted(rng.sample(range(len(rows)), n))
        chosen = [rows[i] for i in idx]
    return chosen


def read_video_bgr_25fps(path: Path) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames: list[np.ndarray] = []
    raw: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw.append(frame)
    cap.release()
    if not raw:
        return []
    if src_fps <= 1.0:
        src_fps = 25.0
    # Resample to 25 fps by nearest source frame.
    duration = len(raw) / src_fps
    n_out = max(1, int(round(duration * 25.0)))
    for i in range(n_out):
        src_i = min(len(raw) - 1, int(round(i * src_fps / 25.0)))
        frames.append(raw[src_i])
    return frames


def crops_aligned(runner: FaceLandmarkRunner, frames: list[np.ndarray]) -> list[np.ndarray]:
    landmarks: list[np.ndarray | None] = []
    for frame in frames:
        lf = runner.process_bgr(frame)
        landmarks.append(lf.landmarks_xy)
    return align_clip_96(frames, landmarks)


def crops_unaligned(runner: FaceLandmarkRunner, frames: list[np.ndarray]) -> list[np.ndarray]:
    settings = runner.settings
    out: list[np.ndarray] = []
    last = np.zeros((settings.mouth_size, settings.mouth_size), dtype=np.uint8)
    for frame in frames:
        lf = runner.process_bgr(frame)
        if lf.landmarks_xy is None:
            out.append(last)
            continue
        h, w = frame.shape[:2]
        roi = stable_lower_face_roi(lf.landmarks_xy, w, h, settings.mouth_indices)
        if roi is None:
            out.append(last)
            continue
        last = crop_mouth_gray(frame, roi, settings.mouth_size)
        out.append(last)
    return out


def decode_crops(
    engine,
    crops: list[np.ndarray],
    *,
    lm: str = "",
) -> tuple[str, float]:
    vid = engine.encode_window(crops)
    if lm == "grid":
        log_probs = engine.log_probs(vid)
        if log_probs is None:
            return "", 0.0
        from silentspeech.inference.decoder import decode_avsr_tokens, greedy_ctc
        from silentspeech.inference.grid_lm import decode_grid_ctc

        greedy = decode_avsr_tokens(greedy_ctc(log_probs), engine.settings.tokens_json)
        text = decode_grid_ctc(log_probs, engine.settings.tokens_json, greedy_text=greedy)
        conf = float(np.exp(log_probs.max(axis=-1).mean())) if log_probs.size else 0.0
        return text, min(1.0, conf)
    if lm == "english":
        log_probs = engine.log_probs(vid)
        if log_probs is None:
            return "", 0.0
        from silentspeech.inference.decoder import decode_avsr_tokens, greedy_ctc
        from silentspeech.inference.english_lm import decode_english_ctc

        greedy = decode_avsr_tokens(greedy_ctc(log_probs), engine.settings.tokens_json)
        text = decode_english_ctc(
            log_probs,
            engine.settings.tokens_json,
            greedy_text=greedy,
        )
        conf = float(np.exp(log_probs.max(axis=-1).mean())) if log_probs.size else 0.0
        return text, min(1.0, conf)
    return engine.infer(vid, adapter=None)


def eval_grid(
    n: int = 40,
    root: Path | None = None,
    *,
    aligned: bool = True,
    beam_size: int = 0,
    lm: str = "",
    prefer_hq: bool = True,
    sample: str = "random",
    seed: int = 0,
    ckpt: Path | None = None,
    torch_pretrained: bool = False,
) -> dict:
    settings = get_settings()
    if beam_size:
        settings.beam_size = beam_size
    data_root = root or Path("data/eval/grid")
    pool = list_grid_clips(data_root, prefer_hq=prefer_hq)
    clips = select_clips(pool, n, sample=sample, seed=seed)
    engine = load_vsr_engine(settings, ckpt=ckpt, torch_pretrained=torch_pretrained)
    if not engine.available:
        return {"ok": False, "error": "vsr_unavailable", "rows": []}
    if not clips:
        return {"ok": False, "error": f"no_grid_clips:{data_root}", "rows": []}
    runner = FaceLandmarkRunner(settings)
    rows = []
    golds: list[str] = []
    preds: list[str] = []
    for sid, gold, path in clips:
        frames = read_video_bgr_25fps(path)
        if aligned:
            crops = crops_aligned(runner, frames)
        else:
            crops = crops_unaligned(runner, frames)
        pred, conf = decode_crops(engine, crops, lm=lm)
        golds.append(gold)
        preds.append(pred)
        rows.append(
            {
                "id": sid,
                "t": len(crops),
                "gold": gold,
                "pred": pred,
                "conf": conf,
                "wer": wer(gold, pred),
                "cer": cer(gold, pred),
            }
        )
    return {
        "ok": True,
        "engine": getattr(engine, "engine_name", "onnx_vsr"),
        "aligned": aligned,
        "beam_size": beam_size,
        "lm": lm,
        "prefer_hq": prefer_hq,
        "sample": sample,
        "seed": seed,
        "pool": len(pool),
        "n": len(rows),
        "wer": corpus_wer(golds, preds),
        "cer": corpus_cer(golds, preds),
        "rows": rows,
    }


def format_table(result: dict) -> str:
    lines = [
        (
            f"engine={result.get('engine')} aligned={result.get('aligned')} "
            f"beam={result.get('beam_size')} lm={result.get('lm') or '-'} "
            f"hq={result.get('prefer_hq')} sample={result.get('sample') or '-'} "
            f"seed={result.get('seed')} pool={result.get('pool')} n={result.get('n')} "
            f"WER={result.get('wer'):.3f} CER={result.get('cer'):.3f}"
        ),
        f"{'WER':>6} {'CER':>6} {'T':>4}  gold / pred",
    ]
    for row in result.get("rows") or []:
        lines.append(f"{row['wer']:6.2f} {row['cer']:6.2f} {row['t']:4d}  GOLD {row['gold']}")
        lines.append(f"{'':6} {'':6} {'':4}  PRED {row['pred']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval Auto-AVSR on public GRID clips")
    parser.add_argument("--n", type=int, default=40, help="Clip count. 0 = all clips in the pool.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--unaligned", action="store_true")
    parser.add_argument("--vcd", action="store_true", help="Force GRID VCD 360x288 even if HQ clips exist")
    parser.add_argument(
        "--sample",
        default="random",
        choices=["random", "first"],
        help="random = seeded subset of the talker. first = alphabetical, which is all 'bin blue' on s1.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beam", type=int, default=0)
    parser.add_argument(
        "--lm",
        default="",
        choices=["", "grid", "english"],
        help="Optional language model. 'grid' is GRID grammar. 'english' is a public 3-gram LM.",
    )
    parser.add_argument("--ckpt", type=Path, default=None, help="PyTorch VisualCtc checkpoint")
    parser.add_argument("--torch-pretrained", action="store_true", help="Use fp32 LRS3 PyTorch weights, not int8 ONNX")
    args = parser.parse_args(argv)
    result = eval_grid(
        args.n,
        args.data,
        aligned=not args.unaligned,
        beam_size=args.beam,
        lm=args.lm,
        prefer_hq=not args.vcd,
        sample=args.sample,
        seed=args.seed,
        ckpt=args.ckpt,
        torch_pretrained=args.torch_pretrained,
    )
    if not result.get("ok"):
        print(result.get("error") or "eval failed", file=sys.stderr)
        return 2
    print(format_table(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
