"""Cache Auto-AVSR aligned 96x96 crops for public train/eval clips."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from silentspeech.config import get_settings
from silentspeech.eval_public import crops_aligned, read_video_bgr_25fps
from silentspeech.splits import split_cremad, split_grid_s1_train, split_grid_s2, split_ravdess
from silentspeech.vision.landmarks import FaceLandmarkRunner

CACHE_ROOT = Path("data/eval/cache")


def cache_path(kind: str, sid: str) -> Path:
    return CACHE_ROOT / kind / f"{sid}.npz"


def save_clip(kind: str, sid: str, gold: str, crops: list[np.ndarray]) -> Path:
    path = cache_path(kind, sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)
    np.savez_compressed(path, crops=arr, gold=np.asarray(gold))
    return path


def load_cached(kind: str, sid: str) -> tuple[list[np.ndarray], str] | None:
    path = cache_path(kind, sid)
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=False)
    crops = [frame for frame in data["crops"]]
    gold = str(data["gold"])
    return crops, gold


def cache_rows(
    kind: str,
    rows: list[tuple[str, str, Path]],
    runner: FaceLandmarkRunner,
    *,
    overwrite: bool = False,
) -> tuple[int, int]:
    done = 0
    skipped = 0
    for i, (sid, gold, video) in enumerate(rows, start=1):
        dest = cache_path(kind, sid)
        if dest.is_file() and not overwrite:
            skipped += 1
            continue
        frames = read_video_bgr_25fps(video)
        crops = crops_aligned(runner, frames)
        save_clip(kind, sid, gold, crops)
        done += 1
        if i % 25 == 0 or i == len(rows):
            print(f"{kind} {i}/{len(rows)} wrote={done} skip={skipped}", flush=True)
    return done, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cache aligned public crops")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--grid-s2", action="store_true")
    parser.add_argument("--grid-s1-train", action="store_true")
    parser.add_argument("--cremad", action="store_true")
    parser.add_argument("--ravdess", action="store_true")
    parser.add_argument("--all-train", action="store_true")
    args = parser.parse_args(argv)
    if not any([args.grid_s2, args.grid_s1_train, args.cremad, args.ravdess, args.all_train]):
        args.all_train = True
    settings = get_settings()
    runner = FaceLandmarkRunner(settings)
    jobs: list[tuple[str, list[tuple[str, str, Path]]]] = []
    if args.grid_s2 or (args.all_train and not args.grid_s1_train):
        train, val = split_grid_s2()
        jobs.append(("grid_s2", train + val))
    if args.grid_s1_train:
        jobs.append(("grid_s1_train", split_grid_s1_train()))
    if args.all_train or args.cremad:
        train, held = split_cremad()
        jobs.append(("cremad", train + held))
    if args.all_train or args.ravdess:
        train, held = split_ravdess()
        jobs.append(("ravdess", train + held))
    if not jobs:
        print("nothing to cache", file=sys.stderr)
        return 2
    for kind, rows in jobs:
        if not rows:
            print(f"{kind}: no clips", file=sys.stderr)
            return 2
        print(f"caching {kind} n={len(rows)}", flush=True)
        cache_rows(kind, rows, runner, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
