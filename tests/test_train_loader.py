from pathlib import Path

import numpy as np
import torch

from silentspeech.data.dataset import UserLipDataset, collate_ctc
from silentspeech.data.recording import save_recording_sample
from silentspeech.models.lip_ctc import LipCTC
from silentspeech.train import ctc_loss, main as train_main


def test_collate_and_forward(tmp_path: Path):
    for t in ["AB", "CD"]:
        crops = [np.random.randint(0, 255, (96, 96), dtype=np.uint8) for _ in range(8)]
        save_recording_sample(tmp_path, t, crops)
    ds = UserLipDataset(tmp_path)
    batch = collate_ctc([ds[0], ds[1]])
    x, targets, in_lens, tgt_lens = batch
    model = LipCTC()
    with torch.no_grad():
        logits = model(x)
    assert logits.shape[0] == x.shape[0]
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1).permute(1, 0, 2)
    loss = ctc_loss(log_probs, targets, in_lens, tgt_lens)
    assert torch.isfinite(loss)


def test_train_cli_writes_checkpoint(tmp_path: Path):
    for t in ["AB", "CD"]:
        crops = [np.random.randint(0, 255, (96, 96), dtype=np.uint8) for _ in range(8)]
        save_recording_sample(tmp_path, t, crops)
    out = tmp_path / "user" / "checkpoint.pt"
    rc = train_main(["--data", str(tmp_path), "--epochs", "1", "--out", str(out), "--batch-size", "2"])
    assert rc == 0
    assert out.is_file()