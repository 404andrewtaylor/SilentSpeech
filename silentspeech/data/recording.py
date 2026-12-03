from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import numpy as np

CAPTURE_MIN_SEC = 3.0
CAPTURE_MAX_SEC = 6.0
CAPTURE_PAD_SEC = 1.2
CAPTURE_SEC_PER_WORD = 0.45
MIN_MOUTH_FRAMES = 5


def majority_mouth_required(n_in: int, min_abs: int = MIN_MOUTH_FRAMES) -> int:
    """Need a majority of submitted frames (and at least min_abs) with a mouth crop."""
    if n_in <= 0:
        return min_abs
    return max(min_abs, (n_in + 1) // 2)


def mouth_frames_sufficient(n_in: int, n_mouths: int, min_abs: int = MIN_MOUTH_FRAMES) -> bool:
    return n_mouths >= majority_mouth_required(n_in, min_abs)


def capture_duration_sec(
    text: str,
    min_sec: float = CAPTURE_MIN_SEC,
    max_sec: float = CAPTURE_MAX_SEC,
) -> float:
    """Silent-articulation window from prompt length, clamped to ~3–6s."""
    words = [w for w in text.strip().split() if w]
    n = max(1, len(words))
    raw = CAPTURE_PAD_SEC + CAPTURE_SEC_PER_WORD * n
    return round(min(max_sec, max(min_sec, raw)), 2)


def list_recording_index(data_dir: Path) -> list[dict]:
    """Saved sample metadata (prompt_id + transcript). No media bytes."""
    items: list[dict] = []
    if not data_dir.is_dir():
        return items
    for sample_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        meta_path = sample_dir / "metadata.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        items.append(
            {
                "id": meta.get("id"),
                "prompt_id": meta.get("prompt_id"),
                "transcript": meta.get("transcript"),
                "frames": meta.get("frames"),
            }
        )
    return items


def save_recording_sample(
    data_dir: Path,
    transcript: str,
    mouth_crops: list[np.ndarray],
    prompt_id: str | None = None,
) -> Path:
    sid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    sample_dir = data_dir / sid
    sample_dir.mkdir(parents=True, exist_ok=True)
    arr = np.stack(mouth_crops, axis=0)
    np.save(sample_dir / "mouth_crops.npy", arr)
    meta = {
        "id": sid,
        "transcript": transcript,
        "prompt_id": prompt_id,
        "frames": int(arr.shape[0]),
        "created_unix": time.time(),
        "video_only": True,
        "audio": False,
    }
    (sample_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return sample_dir