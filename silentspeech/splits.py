"""Held-out public train/eval splits. Eval clips never appear in train."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from silentspeech.eval_cremad import list_cremad_clips
from silentspeech.eval_public import list_grid_clips, select_clips
from silentspeech.eval_ravdess import actor_id_from_clip, list_ravdess_speech

# GRID official eval stays talker s1. Report seeds 0-9, not seed 0 alone.
# Train must exclude the union of those random-40 sets.
GRID_EVAL_TALKER = "s1"
GRID_TRAIN_TALKER = "s2"
GRID_EVAL_N = 40
GRID_EVAL_SEEDS = tuple(range(10))
GRID_S2_VAL_N = 40
GRID_S2_VAL_SEED = 1

# CREMA-D actors 1001-1070 train, 1071-1091 held-out.
CREMAD_TRAIN_MAX = 1070
CREMAD_HELDOUT_MIN = 1071

RAVDESS_TRAIN_ACTOR = "01"
RAVDESS_HELDOUT_ACTOR = "02"


def cremad_actor_id(sid: str) -> str:
    return sid.split("_", 1)[0]


def split_cremad(
    root: Path | None = None,
) -> tuple[list[tuple[str, str, Path]], list[tuple[str, str, Path]]]:
    rows = list_cremad_clips(root or Path("data/eval/cremad"))
    train, held = [], []
    for row in rows:
        actor = int(cremad_actor_id(row[0]))
        if actor <= CREMAD_TRAIN_MAX:
            train.append(row)
        elif actor >= CREMAD_HELDOUT_MIN:
            held.append(row)
    return train, held


def split_ravdess(
    root: Path | None = None,
) -> tuple[list[tuple[str, str, Path]], list[tuple[str, str, Path]]]:
    rows = list_ravdess_speech(root or Path("data/eval/ravdess"))
    train, held = [], []
    for row in rows:
        actor = actor_id_from_clip(row[0], row[2])
        if actor == RAVDESS_TRAIN_ACTOR:
            train.append(row)
        elif actor == RAVDESS_HELDOUT_ACTOR:
            held.append(row)
    return train, held


def cached_rows(kind: str, cache_root: Path | None = None) -> list[tuple[str, str, Path]]:
    root = (cache_root or Path("data/eval/cache")) / kind
    rows: list[tuple[str, str, Path]] = []
    if not root.is_dir():
        return rows
    for path in sorted(root.glob("*.npz")):
        data = np.load(path, allow_pickle=False)
        rows.append((path.stem, str(data["gold"]), path))
    return rows


def split_grid_s2(
    root: Path | None = None,
) -> tuple[list[tuple[str, str, Path]], list[tuple[str, str, Path]]]:
    data_root = root or Path("data/eval/grid_train")
    pool = list_grid_clips(data_root, prefer_hq=False)
    if not pool:
        pool = cached_rows("grid_s2")
    val = select_clips(pool, GRID_S2_VAL_N, sample="random", seed=GRID_S2_VAL_SEED)
    val_ids = {row[0] for row in val}
    train = [row for row in pool if row[0] not in val_ids]
    return train, val


def grid_s1_eval_ids(root: Path | None = None, n: int = 40, seed: int = 0) -> set[str]:
    pool = list_grid_clips(root or Path("data/eval/grid"), prefer_hq=True)
    return {row[0] for row in select_clips(pool, n, sample="random", seed=seed)}


def grid_s1_heldout_ids(
    root: Path | None = None,
    *,
    n: int = GRID_EVAL_N,
    seeds: tuple[int, ...] = GRID_EVAL_SEEDS,
) -> set[str]:
    held: set[str] = set()
    for seed in seeds:
        held |= grid_s1_eval_ids(root, n=n, seed=seed)
    return held


def split_grid_s1_train(
    root: Path | None = None,
    *,
    n_eval: int = GRID_EVAL_N,
    seeds: tuple[int, ...] = GRID_EVAL_SEEDS,
) -> list[tuple[str, str, Path]]:
    """s1 clips that are not in any official random-40 seed 0-9 eval set."""
    data_root = root or Path("data/eval/grid")
    pool = list_grid_clips(data_root, prefer_hq=True)
    held = grid_s1_heldout_ids(data_root, n=n_eval, seeds=seeds)
    if not pool:
        return [row for row in cached_rows("grid_s1_train") if row[0] not in held]
    return [row for row in pool if row[0] not in held]
