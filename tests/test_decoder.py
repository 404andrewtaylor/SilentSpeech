import numpy as np

from silentspeech.inference.decoder import greedy_ctc


def test_greedy_ctc_collapse():
    # T=4, C=5, blank=0
    log_probs = np.full((4, 5), -10.0, dtype=np.float32)
    log_probs[0, 0] = 0.0
    log_probs[1, 2] = 0.0
    log_probs[2, 2] = 0.0
    log_probs[3, 3] = 0.0
    ids = greedy_ctc(log_probs)
    assert ids == [2, 3]