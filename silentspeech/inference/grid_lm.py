"""GRID closed-grammar decoder for Auto-AVSR CTC log-probs.

GRID sentences are six slots: command, color, preposition, letter, digit,
adverb (51 words, 64 000 legal sentences). A visual CTC model trained on
LRS3 often emits phonetically nearby English (`PIM YOU HAVE TWO NOW`).
This module scores every legal GRID sentence with the CTC likelihood and
returns the best one. It is for GRID eval / GRID-style prompts, not
open-vocabulary live captions.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from silentspeech.inference.decoder import decode_avsr_tokens, encode_avsr_text, greedy_ctc
from silentspeech.metrics import normalize_text

GRID_COMMANDS = ("bin", "lay", "place", "set")
GRID_COLORS = ("blue", "green", "red", "white")
GRID_PREPS = ("at", "by", "in", "with")
GRID_LETTERS = tuple(ch for ch in "abcdefghijklmnopqrstuvwxyz" if ch != "w")
GRID_DIGITS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)
GRID_ADVERBS = ("again", "now", "please", "soon")
GRID_SLOTS: tuple[tuple[str, ...], ...] = (
    GRID_COMMANDS,
    GRID_COLORS,
    GRID_PREPS,
    GRID_LETTERS,
    GRID_DIGITS,
    GRID_ADVERBS,
)
GRID_VOCAB = frozenset(w for slot in GRID_SLOTS for w in slot)

try:
    from numba import njit
except Exception:  # pragma: no cover - optional accelerator
    njit = None


def _logsumexp(a: float, b: float) -> float:
    import math

    if a < b:
        a, b = b, a
    if b < -1e20:
        return a
    return a + math.log1p(math.exp(b - a))


def ctc_log_likelihood(log_probs: np.ndarray, labels: list[int], blank: int = 0) -> float:
    """CTC forward log-likelihood of a label sequence (no blanks)."""
    lp = np.asarray(log_probs, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.int32)
    return float(_ctc_log_likelihood_fast(lp, lab, int(blank)))


def _ctc_log_likelihood_numpy(lp: np.ndarray, labels: np.ndarray, blank: int = 0) -> float:
    if lp.ndim != 2 or lp.shape[0] == 0:
        return -1e30
    t_steps = lp.shape[0]
    if labels.size == 0:
        return float(np.sum(lp[:, blank]))
    ext: list[int] = [blank]
    for y in labels.tolist():
        ext.append(int(y))
        ext.append(blank)
    n_states = len(ext)
    neg = -1e30
    alpha = np.full((t_steps, n_states), neg, dtype=np.float64)
    alpha[0, 0] = lp[0, blank]
    if n_states > 1:
        alpha[0, 1] = lp[0, ext[1]]
    for t in range(1, t_steps):
        for s in range(n_states):
            acc = alpha[t - 1, s]
            if s - 1 >= 0:
                acc = _logsumexp(acc, float(alpha[t - 1, s - 1]))
            if s - 2 >= 0 and ext[s] != blank and ext[s] != ext[s - 2]:
                acc = _logsumexp(acc, float(alpha[t - 1, s - 2]))
            alpha[t, s] = acc + lp[t, ext[s]]
    last = float(alpha[t_steps - 1, n_states - 1])
    if n_states > 1:
        last = _logsumexp(last, float(alpha[t_steps - 1, n_states - 2]))
    return last


if njit is not None:

    @njit(cache=True)
    def _ctc_log_likelihood_numba(lp, labels, blank):
        t_steps = lp.shape[0]
        n_lab = labels.shape[0]
        if t_steps == 0:
            return -1e30
        if n_lab == 0:
            total = 0.0
            for t in range(t_steps):
                total += lp[t, blank]
            return total
        n_states = 2 * n_lab + 1
        ext = np.empty(n_states, dtype=np.int32)
        ext[0] = blank
        for i in range(n_lab):
            ext[2 * i + 1] = labels[i]
            ext[2 * i + 2] = blank
        neg = -1e30
        prev = np.full(n_states, neg)
        cur = np.full(n_states, neg)
        prev[0] = lp[0, blank]
        if n_states > 1:
            prev[1] = lp[0, ext[1]]
        for t in range(1, t_steps):
            for s in range(n_states):
                acc = prev[s]
                if s - 1 >= 0:
                    b = prev[s - 1]
                    if b > acc:
                        acc = b + np.log1p(np.exp(acc - b))
                    else:
                        acc = acc + np.log1p(np.exp(b - acc))
                if s - 2 >= 0 and ext[s] != blank and ext[s] != ext[s - 2]:
                    b = prev[s - 2]
                    if b > acc:
                        acc = b + np.log1p(np.exp(acc - b))
                    else:
                        acc = acc + np.log1p(np.exp(b - acc))
                cur[s] = acc + lp[t, ext[s]]
            tmp = prev
            prev = cur
            cur = tmp
        last = prev[n_states - 1]
        if n_states > 1:
            b = prev[n_states - 2]
            if b > last:
                last = b + np.log1p(np.exp(last - b))
            else:
                last = last + np.log1p(np.exp(b - last))
        return last

    def _ctc_log_likelihood_fast(lp: np.ndarray, labels: np.ndarray, blank: int = 0) -> float:
        return float(_ctc_log_likelihood_numba(np.asarray(lp, dtype=np.float64), labels, blank))

else:

    def _ctc_log_likelihood_fast(lp: np.ndarray, labels: np.ndarray, blank: int = 0) -> float:
        return _ctc_log_likelihood_numpy(lp, labels, blank)


@lru_cache(maxsize=4)
def _slot_token_ids(tokens_path: str) -> tuple[tuple[tuple[int, ...], ...], ...]:
    path = Path(tokens_path)
    out: list[tuple[tuple[int, ...], ...]] = []
    for slot in GRID_SLOTS:
        ids: list[tuple[int, ...]] = []
        for word in slot:
            enc = tuple(int(i) for i in encode_avsr_text(word, path))
            if not enc:
                raise ValueError(f"GRID word {word!r} encoded to no tokens")
            ids.append(enc)
        out.append(tuple(ids))
    return tuple(out)


def decode_grid_ctc(
    log_probs: np.ndarray,
    tokens_path: Path,
    *,
    greedy_text: str | None = None,
) -> str:
    """Return the legal GRID sentence with the highest CTC likelihood."""
    del greedy_text  # full grammar search; greedy is unused
    lp = np.asarray(log_probs, dtype=np.float64)
    slot_ids = _slot_token_ids(str(tokens_path))
    best_score = -1e30
    best = (0, 0, 0, 0, 0, 0)
    for i0, tok0 in enumerate(slot_ids[0]):
        for i1, tok1 in enumerate(slot_ids[1]):
            for i2, tok2 in enumerate(slot_ids[2]):
                for i3, tok3 in enumerate(slot_ids[3]):
                    for i4, tok4 in enumerate(slot_ids[4]):
                        prefix = tok0 + tok1 + tok2 + tok3 + tok4
                        for i5, tok5 in enumerate(slot_ids[5]):
                            labels = np.asarray(prefix + tok5, dtype=np.int32)
                            score = _ctc_log_likelihood_fast(lp, labels, 0)
                            if score > best_score:
                                best_score = score
                                best = (i0, i1, i2, i3, i4, i5)
    words = [GRID_SLOTS[s][best[s]] for s in range(6)]
    return " ".join(words).upper()


def greedy_grid_or_open(log_probs: np.ndarray, tokens_path: Path) -> tuple[str, str]:
    ids = greedy_ctc(log_probs)
    greedy = decode_avsr_tokens(ids, tokens_path)
    grid = decode_grid_ctc(log_probs, tokens_path)
    return greedy, grid


def is_grid_sentence(text: str) -> bool:
    words = normalize_text(text).lower().split()
    if len(words) != 6:
        return False
    return all(w in slot for w, slot in zip(words, GRID_SLOTS))
