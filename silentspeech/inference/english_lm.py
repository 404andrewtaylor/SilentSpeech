"""General English CTC decoding with a public n-gram language model.

This is open-vocabulary. It is not the GRID 51-word grammar. The LM is a
LibriSpeech 3-gram trained on public audiobook transcripts (OpenSLR 11).
"""

from __future__ import annotations

import gzip
import math
from functools import lru_cache
from pathlib import Path

from silentspeech.inference.decoder import beam_ctc_nbest, decode_avsr_tokens, greedy_ctc
from silentspeech.inference.grid_lm import ctc_log_likelihood
from silentspeech.metrics import normalize_text

DEFAULT_ARPA = Path("models/lm/3-gram.pruned.1e-7.arpa")
DEFAULT_ARPA_GZ = Path("models/lm/3-gram.pruned.1e-7.arpa.gz")


class NgramLM:
    """Tiny ARPA reader for unigram/bigram/trigram scoring."""

    def __init__(self) -> None:
        self.unigrams: dict[str, tuple[float, float]] = {}
        self.bigrams: dict[tuple[str, str], tuple[float, float]] = {}
        self.trigrams: dict[tuple[str, str, str], float] = {}
        self.order = 1

    def log10_prob(self, word: str, hist: tuple[str, ...]) -> float:
        word = word.lower()
        hist = tuple(h.lower() for h in hist)
        if self.order >= 3 and len(hist) >= 2:
            tri = self.trigrams.get((hist[-2], hist[-1], word))
            if tri is not None:
                return tri
        backoff2 = 0.0
        if self.order >= 2 and hist:
            bi = self.bigrams.get((hist[-1], word))
            if bi is not None:
                if len(hist) >= 2:
                    prev = self.bigrams.get((hist[-2], hist[-1]))
                    backoff2 = prev[1] if prev is not None else 0.0
                return bi[0] + backoff2
            prev = self.bigrams.get((hist[-2], hist[-1])) if len(hist) >= 2 else None
            backoff2 = prev[1] if prev is not None else 0.0
            uni_prev = self.unigrams.get(hist[-1])
            backoff1 = uni_prev[1] if uni_prev is not None else 0.0
            uni = self.unigrams.get(word)
            lp = uni[0] if uni is not None else -6.0
            return lp + backoff1 + backoff2
        uni = self.unigrams.get(word)
        return uni[0] if uni is not None else -6.0

    def sentence_logprob(self, text: str) -> float:
        words = ["<s>"] + normalize_text(text).lower().split() + ["</s>"]
        if len(words) <= 2:
            return -20.0
        total = 0.0
        for i in range(1, len(words)):
            hist = tuple(words[max(0, i - 2) : i])
            total += self.log10_prob(words[i], hist)
        n = max(1, len(words) - 1)
        return total / n


def _parse_arpa_line(line: str, order: int) -> tuple[float, list[str], float] | None:
    """Parse SRILM/KenLM ARPA rows, including tab-separated LibriSpeech files."""
    if "\t" in line:
        left, rest = line.split("\t", 1)
        bow = 0.0
        if "\t" in rest:
            rest, bow_s = rest.rsplit("\t", 1)
            try:
                bow = float(bow_s)
            except ValueError:
                rest = rest + " " + bow_s
        words = [w.lower() for w in rest.split() if w]
        try:
            logp = float(left)
        except ValueError:
            return None
    else:
        parts = line.split()
        if len(parts) < 1 + order:
            return None
        logp = float(parts[0])
        words = [w.lower() for w in parts[1 : 1 + order]]
        bow = float(parts[1 + order]) if len(parts) > 1 + order else 0.0
    if len(words) != order:
        return None
    return logp, words, bow


def _open_arpa(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    gz = Path(str(path) + ".gz")
    if path.is_file():
        return path.open("r", encoding="utf-8", errors="replace")
    if gz.is_file():
        return gzip.open(gz, "rt", encoding="utf-8", errors="replace")
    raise FileNotFoundError(path)


def load_arpa(path: Path | None = None) -> NgramLM:
    src = path or (DEFAULT_ARPA if DEFAULT_ARPA.is_file() else DEFAULT_ARPA_GZ)
    lm = NgramLM()
    section = None
    with _open_arpa(src) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("\\"):
                if line.startswith("\\1-grams"):
                    section = 1
                    lm.order = max(lm.order, 1)
                elif line.startswith("\\2-grams"):
                    section = 2
                    lm.order = max(lm.order, 2)
                elif line.startswith("\\3-grams"):
                    section = 3
                    lm.order = max(lm.order, 3)
                elif line.startswith("\\end"):
                    break
                continue
            if section is None or line.startswith("ngram "):
                continue
            parsed = _parse_arpa_line(line, section)
            if parsed is None:
                continue
            logp, words, bow = parsed
            if section == 1:
                lm.unigrams[words[0]] = (logp, bow)
            elif section == 2:
                lm.bigrams[(words[0], words[1])] = (logp, bow)
            elif section == 3:
                lm.trigrams[(words[0], words[1], words[2])] = logp
    return lm


@lru_cache(maxsize=1)
def default_lm() -> NgramLM | None:
    try:
        return load_arpa()
    except FileNotFoundError:
        return None


def decode_english_ctc(
    log_probs,
    tokens_json: Path,
    *,
    lm: NgramLM | None = None,
    beam_size: int = 16,
    nbest: int = 12,
    lm_weight: float = 0.6,
    greedy_text: str | None = None,
    load_default: bool = True,
) -> str:
    """CTC prefix n-best, then rescore with a general English n-gram."""
    model = lm if lm is not None else (default_lm() if load_default else None)
    greedy = greedy_text if greedy_text is not None else decode_avsr_tokens(greedy_ctc(log_probs), tokens_json)
    if model is None:
        return greedy
    hyps = beam_ctc_nbest(log_probs, beam_size=beam_size, topk=24, nbest=nbest)
    greedy_ids = greedy_ctc(log_probs)
    greedy_ll = ctc_log_likelihood(log_probs, greedy_ids)
    best_text = greedy
    best_score = -1e30
    seen: set[str] = set()
    candidates: list[tuple[str, float]] = [(greedy, greedy_ll)]
    for ids, _beam_ll in hyps:
        text = decode_avsr_tokens(ids, tokens_json)
        # Score every hypothesis with the same CTC forward likelihood so greedy
        # is comparable to n-best. Prefix-beam scores are not on that scale.
        ctc_ll = ctc_log_likelihood(log_probs, ids)
        candidates.append((text, ctc_ll))
    for text, ctc_ll in candidates:
        key = normalize_text(text)
        if not key or key in seen:
            continue
        seen.add(key)
        lm_lp = model.sentence_logprob(text) * math.log(10.0)
        score = float(ctc_ll) + float(lm_weight) * lm_lp
        if score > best_score:
            best_score = score
            best_text = text
    return best_text or greedy
