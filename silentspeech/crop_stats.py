"""Measure Auto-AVSR mouth-crop quality on public talking-head clips."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from silentspeech.config import get_settings
from silentspeech.eval_cremad import list_cremad_clips
from silentspeech.eval_public import (
    crops_aligned,
    list_grid_clips,
    read_video_bgr_25fps,
    select_clips,
)
from silentspeech.vision.landmarks import FaceLandmarkRunner


def _clip_stats(frames: list[np.ndarray], crops: list[np.ndarray]) -> dict:
    n = len(crops)
    zeros = 0
    means: list[float] = []
    stds: list[float] = []
    for crop in crops:
        arr = np.asarray(crop)
        if arr.size == 0 or float(arr.max()) == 0.0:
            zeros += 1
            continue
        means.append(float(arr.mean()))
        stds.append(float(arr.std()))
    h = int(frames[0].shape[0]) if frames else 0
    w = int(frames[0].shape[1]) if frames else 0
    return {
        "frames": n,
        "src_h": h,
        "src_w": w,
        "zero_crops": zeros,
        "zero_frac": (zeros / n) if n else 1.0,
        "crop_mean": float(np.mean(means)) if means else 0.0,
        "crop_std": float(np.mean(stds)) if stds else 0.0,
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "src_h_mean": float(np.mean([r["src_h"] for r in rows])),
        "src_w_mean": float(np.mean([r["src_w"] for r in rows])),
        "frames_mean": float(np.mean([r["frames"] for r in rows])),
        "zero_frac_mean": float(np.mean([r["zero_frac"] for r in rows])),
        "clips_any_zero": int(sum(1 for r in rows if r["zero_crops"] > 0)),
        "clips_all_zero": int(sum(1 for r in rows if r["zero_frac"] >= 0.999)),
        "crop_mean": float(np.mean([r["crop_mean"] for r in rows])),
        "crop_std": float(np.mean([r["crop_std"] for r in rows])),
    }


def collect_grid(n: int, root: Path, *, prefer_hq: bool, seed: int) -> list[dict]:
    settings = get_settings()
    runner = FaceLandmarkRunner(settings)
    pool = list_grid_clips(root, prefer_hq=prefer_hq)
    clips = select_clips(pool, n, sample="random", seed=seed)
    rows = []
    for sid, gold, path in clips:
        frames = read_video_bgr_25fps(path)
        crops = crops_aligned(runner, frames)
        stats = _clip_stats(frames, crops)
        stats["id"] = sid
        stats["gold"] = gold
        rows.append(stats)
    return rows


def collect_cremad(n: int, root: Path) -> list[dict]:
    settings = get_settings()
    runner = FaceLandmarkRunner(settings)
    clips = list_cremad_clips(root)
    if n > 0:
        clips = clips[:n]
    rows = []
    for sid, gold, path in clips:
        frames = read_video_bgr_25fps(path)
        crops = crops_aligned(runner, frames)
        stats = _clip_stats(frames, crops)
        stats["id"] = sid
        stats["gold"] = gold
        rows.append(stats)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GRID vs CREMA-D aligned crop stats")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid", type=Path, default=Path("data/eval/grid"))
    parser.add_argument("--cremad", type=Path, default=Path("data/eval/cremad"))
    parser.add_argument("--vcd", action="store_true")
    args = parser.parse_args(argv)
    grid_rows = collect_grid(args.n, args.grid, prefer_hq=not args.vcd, seed=args.seed)
    cremad_rows = collect_cremad(args.n, args.cremad)
    report = {
        "grid": summarize(grid_rows),
        "cremad": summarize(cremad_rows),
        "grid_hq": not args.vcd,
        "seed": args.seed,
    }
    print(json.dumps(report, indent=2), flush=True)
    if not grid_rows:
        print("no GRID clips", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
