import json
from pathlib import Path

import numpy as np

from silentspeech.inference.decoder import beam_ctc, decode_avsr_tokens, encode_avsr_text, greedy_ctc
from silentspeech.models.lip_ctc import ids_to_text


def test_greedy_ctc_collapse():
    # T=4, C=5, blank=0
    log_probs = np.full((4, 5), -10.0, dtype=np.float32)
    log_probs[0, 0] = 0.0
    log_probs[1, 2] = 0.0
    log_probs[2, 2] = 0.0
    log_probs[3, 3] = 0.0
    ids = greedy_ctc(log_probs)
    assert ids == [2, 3]
    assert beam_ctc(log_probs, beam_size=4) == [2, 3]


def test_ids_to_text_blank_offset():
    assert ids_to_text([]) == ""
    assert ids_to_text([0, 2, 3]) == "AB"  # blank 0 skipped; 2='A', 3='B'
    assert ids_to_text([21, 9]) == "TH"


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


def test_encode_avsr_text_shipped_vocab():
    p = Path("models/pretrained/tokens.json")
    if not p.is_file():
        return
    ids = encode_avsr_text("THE MOON", p)
    assert ids
    text = decode_avsr_tokens(ids, p)
    assert "MOON" in text or "THE" in text