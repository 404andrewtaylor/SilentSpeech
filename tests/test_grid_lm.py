import numpy as np

from silentspeech.inference.grid_lm import (
    GRID_LETTERS,
    GRID_SLOTS,
    GRID_VOCAB,
    ctc_log_likelihood,
    decode_grid_ctc,
    is_grid_sentence,
)


def test_grid_letter_set_omits_w():
    assert "w" not in GRID_LETTERS
    assert "m" in GRID_LETTERS
    assert len(GRID_LETTERS) == 25
    assert len(GRID_VOCAB) == 51
    n = 1
    for slot in GRID_SLOTS:
        n *= len(slot)
    assert n == 64000


def test_is_grid_sentence():
    assert is_grid_sentence("bin blue at f two now")
    assert is_grid_sentence("PLACE RED WITH Z ZERO PLEASE")
    assert not is_grid_sentence("hello there")
    assert not is_grid_sentence("bin blue at w two now")


def test_ctc_log_likelihood_prefers_matching_labels():
    # T=6, C=4, blank=0. Labels [1, 2] should beat [3, 3] if frames support 1 then 2.
    log_probs = np.full((6, 4), -8.0, dtype=np.float32)
    log_probs[:, 0] = -0.2
    log_probs[1, 1] = -0.1
    log_probs[2, 1] = -0.1
    log_probs[4, 2] = -0.1
    log_probs[5, 2] = -0.1
    good = ctc_log_likelihood(log_probs, [1, 2])
    bad = ctc_log_likelihood(log_probs, [3, 3])
    assert good > bad


def test_grid_qy_encode_to_two_tokens():
    from pathlib import Path

    from silentspeech.inference.decoder import encode_avsr_text
    from silentspeech.inference.grid_lm import _slot_token_ids

    tokens = Path("models/pretrained/tokens.json")
    if not tokens.is_file():
        return
    assert len(encode_avsr_text("q", tokens)) == 2
    assert len(encode_avsr_text("y", tokens)) == 2
    slots = _slot_token_ids(str(tokens))
    assert len(slots[3]) == 25
    assert all(len(ids) >= 1 for ids in slots[3])


def test_decode_grid_ctc_on_shipped_tokens():
    from pathlib import Path

    tokens = Path("models/pretrained/tokens.json")
    if not tokens.is_file():
        return
    # Fake a short CTC path that is not GRID; decoder must still emit a GRID sentence.
    log_probs = np.full((12, 5049), -12.0, dtype=np.float32)
    log_probs[:, 0] = -0.1
    text = decode_grid_ctc(log_probs, tokens)
    assert is_grid_sentence(text)
