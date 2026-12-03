import json
from pathlib import Path

import numpy as np

from silentspeech.data.dataset import UserLipDataset
from silentspeech.data.recording import save_recording_sample
from silentspeech.models.lip_ctc import char_to_index


def test_char_to_index_blank_offset():
    assert char_to_index("A") > 0
    assert char_to_index(" ") == char_to_index(" ")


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
