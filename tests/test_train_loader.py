from pathlib import Path

import numpy as np
import torch

from silentspeech.data.dataset import UserLipDataset, collate_ctc
from silentspeech.data.recording import save_recording_sample
from silentspeech.inference.decoder import greedy_ctc
from silentspeech.models.lip_ctc import LipCTC, ids_to_text
from silentspeech.train import card_set_size, ctc_loss, main as train_main, related_to_label, train_epoch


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


def test_freeze_encoder_cli_keeps_cnn_weights(tmp_path: Path):
    for t in ["AB", "CD"]:
        crops = [np.random.randint(0, 255, (96, 96), dtype=np.uint8) for _ in range(8)]
        save_recording_sample(tmp_path, t, crops)
    src = tmp_path / "src.pt"
    out = tmp_path / "out.pt"
    model = LipCTC()
    before = {k: v.detach().clone() for k, v in model.cnn.state_dict().items()}
    torch.save({"state_dict": model.state_dict(), "num_classes": model.fc.out_features, "epochs": 0}, src)
    rc = train_main(
        [
            "--data",
            str(tmp_path),
            "--epochs",
            "1",
            "--out",
            str(out),
            "--resume-from",
            str(src),
            "--freeze-encoder",
            "--batch-size",
            "2",
            "--no-protect-cards",
        ]
    )
    assert rc == 0
    loaded = torch.load(out, map_location="cpu", weights_only=False)
    for k, v in before.items():
        assert torch.equal(v, loaded["state_dict"][f"cnn.{k}"]), k


def test_train_cli_writes_checkpoint(tmp_path: Path):
    for t in ["AB", "CD"]:
        crops = [np.random.randint(0, 255, (96, 96), dtype=np.uint8) for _ in range(8)]
        save_recording_sample(tmp_path, t, crops)
    out = tmp_path / "user" / "checkpoint.pt"
    rc = train_main(["--data", str(tmp_path), "--epochs", "1", "--out", str(out), "--batch-size", "2"])
    assert rc == 0
    assert out.is_file()
    assert out.with_name("checkpoint.best.pt").is_file()


def test_lipctc_is_small_enough_to_train():
    n = sum(p.numel() for p in LipCTC().parameters())
    assert n < 5_000_000


def test_freeze_encoder_leaves_lstm_trainable():
    model = LipCTC()
    model.freeze_encoder()
    assert all(not p.requires_grad for p in model.cnn.parameters())
    assert any(p.requires_grad for p in model.lstm.parameters())
    assert any(p.requires_grad for p in model.fc.parameters())
    n_train = sum(p.numel() for p in model.trainable_parameters())
    n_all = sum(p.numel() for p in model.parameters())
    assert n_train < n_all
    assert n_train > 0


def test_card_set_size_expands():
    assert card_set_size(0, 80, 33) == 4
    assert card_set_size(20, 80, 33) == 8
    assert card_set_size(40, 80, 33) == 16
    assert card_set_size(60, 80, 33) == 33
    assert card_set_size(0, 1, 2) == 2


def test_related_to_label():
    assert related_to_label("POP BOB MOM", "POP BOB MOM")
    assert related_to_label("BUY MY PIE", "BUY MY PIE")
    assert not related_to_label("POP BOB MOM", "")
    assert not related_to_label("POP BOB MOM", "TH")
    assert not related_to_label("POP BOB MOM", "E")
    assert not related_to_label("THE MOON MOVED OVER THE POOL", "E")
    assert not related_to_label("ADD THE SUM TO THE PRODUCT ON THE PAGE.", "EHIRC THE SHIP")
    assert related_to_label("MAP A BABY", "MAP BABY")


def test_overfit_two_short_clips(tmp_path: Path):
    """Train/decode path must memorize two labeled windows, not collapse to blank."""
    for text, val in [("POP", 40), ("MOM", 200)]:
        crops = [np.full((96, 96), val, dtype=np.uint8) for _ in range(16)]
        save_recording_sample(tmp_path, text, crops)
    ds = UserLipDataset(tmp_path)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True, collate_fn=collate_ctc)
    device = torch.device("cpu")
    torch.manual_seed(0)
    model = LipCTC().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(60):
        train_epoch(model, loader, opt, device)
    model.eval()
    preds = []
    for i in range(len(ds)):
        x, _y, _n = ds[i]
        with torch.no_grad():
            logp = torch.nn.functional.log_softmax(model(x.unsqueeze(0).unsqueeze(0)), dim=-1)[0]
        preds.append(ids_to_text(greedy_ctc(logp)))
    golds = [t for _p, t in ds.samples]
    hits = sum(1 for g, p in zip(golds, preds) if related_to_label(g, p))
    assert hits >= 1, f"golds={golds} preds={preds}"
