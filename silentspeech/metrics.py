from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9' ]+", " ", (text or "").upper())
    return " ".join(cleaned.split())


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i, rw in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(hyp, start=1):
            cur = dp[j]
            if rw == hw:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def wer(gold: str, pred: str) -> float:
    ref = normalize_text(gold).split()
    hyp = normalize_text(pred).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / float(len(ref))


def cer(gold: str, pred: str) -> float:
    ref = list(normalize_text(gold).replace(" ", ""))
    hyp = list(normalize_text(pred).replace(" ", ""))
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / float(len(ref))


def corpus_wer(golds: list[str], preds: list[str]) -> float:
    dist = 0
    n = 0
    for g, p in zip(golds, preds):
        ref = normalize_text(g).split()
        hyp = normalize_text(p).split()
        if not ref:
            dist += len(hyp)
            n += 1 if hyp else 0
            continue
        dist += _edit_distance(ref, hyp)
        n += len(ref)
    return (dist / float(n)) if n else 0.0


def corpus_cer(golds: list[str], preds: list[str]) -> float:
    dist = 0
    n = 0
    for g, p in zip(golds, preds):
        ref = list(normalize_text(g).replace(" ", ""))
        hyp = list(normalize_text(p).replace(" ", ""))
        if not ref:
            dist += len(hyp)
            n += 1 if hyp else 0
            continue
        dist += _edit_distance(ref, hyp)
        n += len(ref)
    return (dist / float(n)) if n else 0.0
