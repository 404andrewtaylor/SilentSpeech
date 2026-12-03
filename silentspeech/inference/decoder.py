from __future__ import annotations

import json
from pathlib import Path


def greedy_ctc(log_probs, blank: int = 0) -> list[int]:
    """log_probs: (T, C) numpy or torch."""
    import numpy as np

    if hasattr(log_probs, "detach"):
        log_probs = log_probs.detach().cpu().numpy()
    ids = np.argmax(log_probs, axis=-1).tolist()
    collapsed: list[int] = []
    prev = None
    for i in ids:
        if i == prev:
            continue
        collapsed.append(i)
        prev = i
    return [i for i in collapsed if i != blank]


def decode_avsr_tokens(token_ids: list[int], tokens_path: Path) -> str:
    data = json.loads(tokens_path.read_text())
    # Shipped Auto-AVSR tokens.json is a JSON list, not {pieces: ...}.
    if isinstance(data, list):
        pieces = data
    elif isinstance(data, dict):
        pieces = data.get("pieces") or data.get("vocab") or []
    else:
        pieces = []
    # HF tokens.json from auto-avsr repo: list of strings, blank at 0, unk at end
    out = []
    spm_end = len(pieces) - 1
    for tid in token_ids:
        if tid <= 0 or tid >= spm_end:
            continue
        piece = pieces[tid] if tid < len(pieces) else ""
        if piece.startswith("▁"):
            if out:
                out.append(" ")
            out.append(piece[1:])
        else:
            out.append(piece)
    text = "".join(out).strip()
    return text