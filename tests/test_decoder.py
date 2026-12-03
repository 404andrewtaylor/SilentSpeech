import json
from pathlib import Path

import numpy as np

from silentspeech.inference.decoder import decode_avsr_tokens, greedy_ctc


def test_greedy_ctc_collapse():
    # T=4, C=5, blank=0
    log_probs = np.full((4, 5), -10.0, dtype=np.float32)
    log_probs[0, 0] = 0.0
    log_probs[1, 2] = 0.0
    log_probs[2, 2] = 0.0
    log_probs[3, 3] = 0.0
    ids = greedy_ctc(log_probs)
    assert ids == [2, 3]


def test_decode_avsr_tokens_accepts_json_list(tmp_path: Path):
    p = tmp_path / "tokens.json"
    p.write_text(json.dumps(["<blank>", "<unk>", "▁HI", "THERE", "<eos>"]))
    text = decode_avsr_tokens([2, 3], p)
    assert isinstance(text, str)
    assert "HI" in text


def test_decode_avsr_tokens_shipped_list_does_not_raise():
    p = Path("models/pretrained/tokens.json")
    if not p.is_file():
        return
    data = json.loads(p.read_text())
    assert isinstance(data, list)
    text = decode_avsr_tokens([10, 20, 30], p)
    assert isinstance(text, str)