from pathlib import Path

from silentspeech.splits import (
    CREMAD_HELDOUT_MIN,
    CREMAD_TRAIN_MAX,
    cremad_actor_id,
    grid_s1_eval_ids,
    grid_s1_heldout_ids,
    split_cremad,
    split_grid_s1_train,
    split_grid_s2,
)


def test_cremad_actor_id():
    assert cremad_actor_id("1001_IEO_NEU_XX") == "1001"


def test_cremad_split_is_disjoint_when_local_clips_exist():
    root = Path("data/eval/cremad")
    if not root.is_dir():
        return
    train, held = split_cremad(root)
    if not train or not held:
        return
    train_ids = {row[0] for row in train}
    held_ids = {row[0] for row in held}
    assert train_ids.isdisjoint(held_ids)
    assert all(int(cremad_actor_id(sid)) <= CREMAD_TRAIN_MAX for sid in train_ids)
    assert all(int(cremad_actor_id(sid)) >= CREMAD_HELDOUT_MIN for sid in held_ids)


def test_grid_s2_val_not_in_train_when_present():
    root = Path("data/eval/grid_train")
    if not root.is_dir():
        return
    train, val = split_grid_s2(root)
    if not train:
        return
    assert {row[0] for row in train}.isdisjoint({row[0] for row in val})


def test_grid_s1_train_excludes_random40_eval():
    root = Path("data/eval/grid")
    if not root.is_dir():
        return
    train = split_grid_s1_train(root)
    if not train:
        return
    eval_ids = grid_s1_eval_ids(root, n=40, seed=0)
    held = grid_s1_heldout_ids(root)
    assert eval_ids
    assert held
    assert eval_ids <= held
    assert {row[0] for row in train}.isdisjoint(held)
    for seed in range(10):
        assert {row[0] for row in train}.isdisjoint(grid_s1_eval_ids(root, n=40, seed=seed))
