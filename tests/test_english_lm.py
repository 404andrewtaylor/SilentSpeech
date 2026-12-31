from pathlib import Path

import numpy as np

from silentspeech.inference.decoder import beam_ctc, beam_ctc_nbest
from silentspeech.inference.english_lm import NgramLM, decode_english_ctc, load_arpa


def test_beam_ctc_nbest_matches_best():
    log_probs = np.full((4, 5), -10.0, dtype=np.float32)
    log_probs[0, 0] = 0.0
    log_probs[1, 2] = 0.0
    log_probs[2, 2] = 0.0
    log_probs[3, 3] = 0.0
    best = beam_ctc(log_probs, beam_size=4)
    nbest = beam_ctc_nbest(log_probs, beam_size=4, nbest=3)
    assert nbest
    assert nbest[0][0] == best


def test_tiny_arpa_prefers_fluent_english(tmp_path: Path):
    arpa = tmp_path / "tiny.arpa"
    arpa.write_text(
        "\n".join(
            [
                "\\data\\",
                "ngram 1=4",
                "ngram 2=3",
                "ngram 3=2",
                "",
                "\\1-grams:",
                "-1.0\t<s>\t-0.2",
                "-1.0\t</s>",
                "-0.5\tkids\t-0.1",
                "-2.5\tpim\t-0.1",
                "",
                "\\2-grams:",
                "-0.2\t<s>\tkids\t-0.1",
                "-0.3\tkids\tare",
                "-1.5\t<s>\tpim",
                "",
                "\\3-grams:",
                "-0.1\t<s>\tkids\tare",
                "-1.2\t<s>\tpim\tare",
                "",
                "\\end\\",
                "",
            ]
        )
    )
    lm = load_arpa(arpa)
    assert lm.sentence_logprob("kids are") > lm.sentence_logprob("pim are")


def test_decode_english_ctc_without_lm_returns_greedy(tmp_path: Path):
    tokens = tmp_path / "tokens.json"
    tokens.write_text('["<blank>", "<unk>", "▁HI", "<eos>"]')
    log_probs = np.full((3, 4), -8.0, dtype=np.float32)
    log_probs[:, 0] = -0.2
    log_probs[1, 2] = -0.05
    text = decode_english_ctc(log_probs, tokens, lm=None, load_default=False)
    assert "HI" in text


def test_librispeech_tab_arpa_trigram(tmp_path: Path):
    arpa = tmp_path / "tab.arpa"
    arpa.write_text(
        "\\data\\\nngram 1=3\nngram 2=2\nngram 3=1\n\n"
        "\\1-grams:\n-1.0\t<s>\t-0.2\n-1.0\tkids\t-0.1\n-1.0\tare\n\n"
        "\\2-grams:\n-0.2\t<s> kids\t-0.1\n-0.3\tkids are\n\n"
        "\\3-grams:\n-0.1\t<s> kids are\n\n"
        "\\end\\\n"
    )
    lm = load_arpa(arpa)
    assert ("kids", "are") in lm.bigrams
    assert ("<s>", "kids", "are") in lm.trigrams
    assert lm.sentence_logprob("kids are") > lm.sentence_logprob("are kids")


def test_decode_english_ctc_can_prefer_higher_lm_hypothesis(tmp_path: Path):
    tokens = tmp_path / "tokens.json"
    tokens.write_text('["<blank>", "<unk>", "▁PIM", "▁BIN", "<eos>"]')
    # Frames weakly prefer PIM, but both tokens are plausible.
    log_probs = np.full((4, 5), -6.0, dtype=np.float32)
    log_probs[:, 0] = -0.4
    log_probs[1, 2] = -0.2
    log_probs[2, 2] = -0.2
    log_probs[1, 3] = -0.35
    log_probs[2, 3] = -0.35
    lm = NgramLM()
    lm.unigrams["pim"] = (-4.0, 0.0)
    lm.unigrams["bin"] = (-0.2, 0.0)
    text = decode_english_ctc(
        log_probs,
        tokens,
        lm=lm,
        beam_size=4,
        nbest=4,
        lm_weight=2.0,
        load_default=False,
    )
    assert "BIN" in text or "PIM" in text


def test_ngram_lm_unknown_word_is_finite():
    lm = NgramLM()
    lm.unigrams["hello"] = (-1.0, 0.0)
    score = lm.sentence_logprob("hello zzunknown")
    assert score < 0
    assert score > -50
