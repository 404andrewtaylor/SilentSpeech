from __future__ import annotations

import json
from pathlib import Path


def _as_numpy(log_probs):
    import numpy as np

    if hasattr(log_probs, "detach"):
        log_probs = log_probs.detach().cpu().numpy()
    return np.asarray(log_probs)


def greedy_ctc(log_probs, blank: int = 0) -> list[int]:
    """log_probs: (T, C) numpy or torch."""
    import numpy as np

    log_probs = _as_numpy(log_probs)
    ids = np.argmax(log_probs, axis=-1).tolist()
    collapsed: list[int] = []
    prev = None
    for i in ids:
        if i == prev:
            continue
        collapsed.append(i)
        prev = i
    return [i for i in collapsed if i != blank]


def _logsumexp(a: float, b: float) -> float:
    import math

    if a < b:
        a, b = b, a
    if b < -1e20:
        return a
    return a + math.log1p(math.exp(b - a))


def beam_ctc(log_probs, blank: int = 0, beam_size: int = 8, topk: int = 16) -> list[int]:
    """Prefix beam search. log_probs: (T, C). Same blank/collapse rules as greedy.

    Only the top-k classes at each frame are expanded so a 5049-way CTC head
    stays usable on CPU.
    """
    import numpy as np

    log_probs = _as_numpy(log_probs)
    t_steps, n_classes = log_probs.shape
    neg_inf = -1e30
    k = max(1, min(int(topk), n_classes))
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
    for t in range(t_steps):
        lp = log_probs[t]
        cand = np.argpartition(lp, -k)[-k:]
        classes = [int(c) for c in cand if int(c) != blank]
        nxt: dict[tuple[int, ...], tuple[float, float]] = {}
        for prefix, (p_b, p_nb) in beam.items():
            p_tot = _logsumexp(p_b, p_nb)
            b0, n0 = nxt.get(prefix, (neg_inf, neg_inf))
            nxt[prefix] = (_logsumexp(b0, p_tot + float(lp[blank])), n0)
            for c in classes:
                ext = prefix + (c,)
                if prefix and prefix[-1] == c:
                    b1, n1 = nxt.get(ext, (neg_inf, neg_inf))
                    nxt[ext] = (b1, _logsumexp(n1, p_b + float(lp[c])))
                    b2, n2 = nxt[prefix]
                    nxt[prefix] = (b2, _logsumexp(n2, p_nb + float(lp[c])))
                else:
                    b1, n1 = nxt.get(ext, (neg_inf, neg_inf))
                    nxt[ext] = (b1, _logsumexp(n1, p_tot + float(lp[c])))
        scored = sorted(nxt.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]), reverse=True)
        beam = dict(scored[:beam_size])
    best = max(beam.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]))[0]
    return list(best)


def beam_ctc_nbest(
    log_probs,
    blank: int = 0,
    beam_size: int = 8,
    topk: int = 16,
    nbest: int = 8,
) -> list[tuple[list[int], float]]:
    """Return up to `nbest` CTC prefixes with log-likelihoods."""
    import numpy as np

    log_probs = _as_numpy(log_probs)
    t_steps, n_classes = log_probs.shape
    neg_inf = -1e30
    k = max(1, min(int(topk), n_classes))
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
    for t in range(t_steps):
        lp = log_probs[t]
        cand = np.argpartition(lp, -k)[-k:]
        classes = [int(c) for c in cand if int(c) != blank]
        nxt: dict[tuple[int, ...], tuple[float, float]] = {}
        for prefix, (p_b, p_nb) in beam.items():
            p_tot = _logsumexp(p_b, p_nb)
            b0, n0 = nxt.get(prefix, (neg_inf, neg_inf))
            nxt[prefix] = (_logsumexp(b0, p_tot + float(lp[blank])), n0)
            for c in classes:
                ext = prefix + (c,)
                if prefix and prefix[-1] == c:
                    b1, n1 = nxt.get(ext, (neg_inf, neg_inf))
                    nxt[ext] = (b1, _logsumexp(n1, p_b + float(lp[c])))
                    b2, n2 = nxt[prefix]
                    nxt[prefix] = (b2, _logsumexp(n2, p_nb + float(lp[c])))
                else:
                    b1, n1 = nxt.get(ext, (neg_inf, neg_inf))
                    nxt[ext] = (b1, _logsumexp(n1, p_tot + float(lp[c])))
        scored = sorted(nxt.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]), reverse=True)
        beam = dict(scored[:beam_size])
    ranked = sorted(beam.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]), reverse=True)
    out: list[tuple[list[int], float]] = []
    for prefix, (p_b, p_nb) in ranked[: max(1, int(nbest))]:
        out.append((list(prefix), float(_logsumexp(p_b, p_nb))))
    return out


def decode_log_probs(log_probs, blank: int = 0, beam_size: int = 0) -> list[int]:
    if beam_size and beam_size > 1:
        return beam_ctc(log_probs, blank=blank, beam_size=beam_size)
    return greedy_ctc(log_probs, blank=blank)


def load_avsr_pieces(tokens_path: Path) -> list[str]:
    data = json.loads(tokens_path.read_text())
    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict):
        pieces = data.get("pieces") or data.get("vocab") or []
        return [str(x) for x in pieces]
    return []


def decode_avsr_tokens(token_ids: list[int], tokens_path: Path) -> str:
    pieces = load_avsr_pieces(tokens_path)
    out: list[str] = []
    spm_end = len(pieces) - 1
    for tid in token_ids:
        if tid <= 0 or tid >= spm_end:
            continue
        piece = pieces[tid] if tid < len(pieces) else ""
        if not piece or piece.startswith("<"):
            continue
        if piece.startswith("▁"):
            if out:
                out.append(" ")
            out.append(piece[1:])
        else:
            out.append(piece)
    return "".join(out).strip()


def encode_avsr_text(text: str, tokens_path: Path) -> list[int]:
    """Greedy longest-match SentencePiece-style encode (no .model file)."""
    pieces = load_avsr_pieces(tokens_path)
    by_len: dict[int, dict[str, int]] = {}
    max_len = 0
    for i, p in enumerate(pieces):
        if not p or p.startswith("<"):
            continue
        by_len.setdefault(len(p), {})[p] = i
        if len(p) > max_len:
            max_len = len(p)
    cleaned = "".join(ch if ch.isalnum() or ch in " '" else " " for ch in text.upper())
    words = [w for w in cleaned.split() if w]
    ids: list[int] = []
    for word in words:
        remaining = "▁" + word
        while remaining:
            matched = None
            for n in range(min(max_len, len(remaining)), 0, -1):
                chunk = remaining[:n]
                idx = by_len.get(n, {}).get(chunk)
                if idx is not None:
                    matched = idx
                    remaining = remaining[n:]
                    break
            if matched is None:
                remaining = remaining[1:]
                continue
            ids.append(matched)
    return ids