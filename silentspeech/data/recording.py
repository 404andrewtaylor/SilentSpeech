from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import numpy as np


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