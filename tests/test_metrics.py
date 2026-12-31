from silentspeech.metrics import cer, corpus_wer, normalize_text, wer


def test_normalize_and_wer_exact():
    assert normalize_text("Bin blue at F2 now!") == "BIN BLUE AT F2 NOW"
    assert wer("bin blue at f2 now", "BIN BLUE AT F2 NOW") == 0.0
    assert cer("abc", "abc") == 0.0


def test_wer_one_substitution():
    assert wer("place red at l9 soon", "place blue at l9 soon") == 1.0 / 5.0


def test_corpus_wer_weights_by_reference_length():
    golds = ["a b", "c d e f"]
    preds = ["a b", "c d e x"]
    assert abs(corpus_wer(golds, preds) - (1.0 / 6.0)) < 1e-9
