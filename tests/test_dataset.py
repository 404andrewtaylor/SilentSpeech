import json
from pathlib import Path

import numpy as np

from silentspeech.data.dataset import UserLipDataset, _sample_weight
from silentspeech.data.recording import save_recording_sample
from silentspeech.models.lip_ctc import char_to_index


def test_char_to_index_blank_offset():
    assert char_to_index("A") > 0
    assert char_to_index(" ") == char_to_index(" ")
    assert char_to_index("A") == 2
    assert char_to_index(" ") == 1


def test_sample_weight_upsamples_cards():
    card = _sample_weight({}, "POP BOB MOM")
    passage = _sample_weight({"passage_id": "p001"}, "THE MOON MOVED OVER THE POOL")
    assert card > passage
    assert passage == 1.0


def test_user_dataset_loader(tmp_path: Path):
    crops = [np.ones((96, 96), dtype=np.uint8) * i for i in range(10)]
    save_recording_sample(tmp_path, "HI", crops, "t1")
    ds = UserLipDataset(tmp_path)
    assert len(ds) == 1
    x, y, n = ds[0]
    assert x.shape[0] == 10
    assert n == len(y)


def test_user_dataset_skips_excluded(tmp_path: Path):
    crops = [np.ones((96, 96), dtype=np.uint8) for _ in range(5)]
    save_recording_sample(tmp_path, "NO", crops, "bad1")
    bad_dir = next(p for p in tmp_path.iterdir() if p.is_dir())
    meta = json.loads((bad_dir / "metadata.json").read_text())
    meta["exclude"] = True
    (bad_dir / "metadata.json").write_text(json.dumps(meta))
    save_recording_sample(tmp_path, "OK", crops, "good1")
    ds = UserLipDataset(tmp_path)
    assert len(ds) == 1
    _, _, n = ds[0]
    assert n == 2
    assert ds.skipped[0][1] == "exclude_or_bad"


def test_user_dataset_skips_unusable_clips(tmp_path: Path):
    ok = [np.full((96, 96), 40, dtype=np.uint8) for _ in range(8)]
    save_recording_sample(tmp_path, "OKAY", ok, "keep")

    tiny = [np.full((96, 96), 40, dtype=np.uint8) for _ in range(2)]
    save_recording_sample(tmp_path, "HI", tiny, "tiny")

    black = [np.zeros((96, 96), dtype=np.uint8) for _ in range(8)]
    save_recording_sample(tmp_path, "NO", black, "black")

    save_recording_sample(
        tmp_path,
        "THIS LABEL IS FAR TOO LONG FOR EIGHT FRAMES OF MOUTH",
        ok,
        "mismatch",
    )

    lost = save_recording_sample(tmp_path, "FACE", ok, "lost")
    meta_path = lost / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["face_ok_frac"] = 0.2
    meta_path.write_text(json.dumps(meta))

    ds = UserLipDataset(tmp_path)
    reasons = {r for _, r in ds.skipped}
    assert len(ds) == 1
    assert "tiny_n_frames" in reasons
    assert "empty_crops" in reasons
    assert "ctc_len_mismatch" in reasons
    assert "face_lost_majority" in reasons
