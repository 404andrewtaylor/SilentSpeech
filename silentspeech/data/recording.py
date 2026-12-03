from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

import numpy as np

CAPTURE_MIN_SEC = 3.0
CAPTURE_MAX_SEC = 6.0
CAPTURE_PAD_SEC = 1.2
CAPTURE_SEC_PER_WORD = 0.45
MIN_MOUTH_FRAMES = 5
FACE_DROP_FRAC = 0.85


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
    extra: dict | None = None,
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
    if extra:
        for key, value in extra.items():
            if key not in meta:
                meta[key] = value
    (sample_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return sample_dir


def segment_stream_by_timestamps(
    frame_times_ms: Sequence[float],
    windows: Sequence[tuple[float, float]],
) -> list[list[int]]:
    """Assign each stream frame index to a sentence window [start_ms, end_ms).

    Frames in gaps (sentence pauses) are unassigned. Each frame maps to at
    most one window. Unsorted windows are tolerated.
    """
    assigned: list[list[int]] = [[] for _ in windows]
    if not frame_times_ms or not windows:
        return assigned
    ordered = sorted(
        ((orig_i, float(start), float(end)) for orig_i, (start, end) in enumerate(windows)),
        key=lambda row: (row[1], row[2], row[0]),
    )
    w_iter = 0
    for frame_i, raw_t in enumerate(frame_times_ms):
        t = float(raw_t)
        while w_iter < len(ordered) and t >= ordered[w_iter][2]:
            w_iter += 1
        if w_iter >= len(ordered):
            break
        orig_i, start, end = ordered[w_iter]
        if start <= t < end:
            assigned[orig_i].append(frame_i)
    return assigned


class PassageSession:
    """Incremental mouth-crop stream. JPEG frames are discarded after cropping."""

    def __init__(self, session_id: str, passage_id: str = "passage-v1") -> None:
        self.session_id = session_id
        self.passage_id = passage_id
        self.t_ms: list[float] = []
        self.face_ok: list[bool] = []
        self.mouth_ok: list[bool] = []
        self.crops: list[np.ndarray | None] = []
        self.last_crop: np.ndarray | None = None
        self.last_face_ok = False
        self.last_mouth_ok = False

    def add_frame(
        self,
        t_ms: float,
        crop: np.ndarray | None,
        face_in_frame: bool,
        mouth_ok: bool,
    ) -> None:
        stored = None
        if crop is not None and mouth_ok:
            stored = np.ascontiguousarray(crop, dtype=np.uint8)
            self.last_crop = stored
        self.t_ms.append(float(t_ms))
        self.face_ok.append(bool(face_in_frame))
        self.mouth_ok.append(bool(mouth_ok and stored is not None))
        self.crops.append(stored)
        self.last_face_ok = bool(face_in_frame)
        self.last_mouth_ok = bool(mouth_ok and stored is not None)

    def __len__(self) -> int:
        return len(self.t_ms)


def save_passage_segments(
    data_dir: Path,
    session: PassageSession,
    sentences: Sequence[dict],
) -> list[Path]:
    """Split a continuous capture into per-sentence training samples."""
    windows = [(float(s["t_start_ms"]), float(s["t_end_ms"])) for s in sentences]
    groups = segment_stream_by_timestamps(session.t_ms, windows)
    saved: list[Path] = []
    for sent, idxs in zip(sentences, groups):
        mouths: list[np.ndarray] = []
        n_face = 0
        n_mouth = 0
        for i in idxs:
            if session.face_ok[i]:
                n_face += 1
            crop = session.crops[i]
            if session.mouth_ok[i] and crop is not None:
                n_mouth += 1
                mouths.append(crop)
        if not mouths:
            continue
        n_stream = len(idxs)
        extra = {
            "passage_id": session.passage_id,
            "passage_session": session.session_id,
            "t_start_ms": float(sent["t_start_ms"]),
            "t_end_ms": float(sent["t_end_ms"]),
            "stream_frames": n_stream,
            "face_ok_frac": (n_face / n_stream) if n_stream else 0.0,
            "mouth_ok_frac": (n_mouth / n_stream) if n_stream else 0.0,
            "face_drop": bool(n_stream) and (n_face / n_stream) < FACE_DROP_FRAC,
        }
        path = save_recording_sample(
            data_dir,
            str(sent.get("text") or ""),
            mouths,
            prompt_id=str(sent.get("id") or "") or None,
            extra=extra,
        )
        saved.append(path)
    return saved