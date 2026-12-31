"""Offline visual eval on public RAVDESS talking-head speech clips."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from silentspeech.config import get_settings
from silentspeech.eval_public import crops_aligned, decode_crops, format_table, read_video_bgr_25fps
from silentspeech.inference.onnx_vsr import OnnxVsrEngine
from silentspeech.metrics import cer, corpus_cer, corpus_wer, wer
from silentspeech.vision.landmarks import FaceLandmarkRunner

STATEMENTS = {
    "01": "kids are talking by the door",
    "02": "dogs are sitting by the door",
}


def list_ravdess_speech(root: Path) -> list[tuple[str, str, Path]]:
    rows: list[tuple[str, str, Path]] = []
    for path in sorted(root.rglob("02-01-*.mp4")):
        parts = path.stem.split("-")
        if len(parts) < 5:
            continue
        gold = STATEMENTS.get(parts[4])
        if not gold:
            continue
        rows.append((path.stem, gold, path))
    return rows


def eval_ravdess(n: int = 60, root: Path | None = None, *, lm: str = "") -> dict:
    settings = get_settings()
    data_root = root or Path("data/eval/ravdess")
    clips = list_ravdess_speech(data_root)[: max(1, n)]
    engine = OnnxVsrEngine(settings)
    if not engine.available:
        return {"ok": False, "error": "onnx_unavailable", "rows": []}
    if not clips:
        return {"ok": False, "error": f"no_ravdess_clips:{data_root}", "rows": []}
    runner = FaceLandmarkRunner(settings)
    rows = []
    golds: list[str] = []
    preds: list[str] = []
    for sid, gold, path in clips:
        frames = read_video_bgr_25fps(path)
        crops = crops_aligned(runner, frames)
        pred, conf = decode_crops(engine, crops, lm=lm)
        golds.append(gold)
        preds.append(pred)
        rows.append(
            {
                "id": sid,
                "t": len(crops),
                "gold": gold,
                "pred": pred,
                "conf": conf,
                "wer": wer(gold, pred),
                "cer": cer(gold, pred),
            }
        )
    return {
        "ok": True,
        "engine": "onnx_vsr",
        "aligned": True,
        "beam_size": 0,
        "lm": lm,
        "n": len(rows),
        "wer": corpus_wer(golds, preds),
        "cer": corpus_cer(golds, preds),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval Auto-AVSR on public RAVDESS speech videos")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--lm", default="", choices=["", "english"])
    args = parser.parse_args(argv)
    result = eval_ravdess(args.n, args.data, lm=args.lm)
    if not result.get("ok"):
        print(result.get("error") or "eval failed", file=sys.stderr)
        return 2
    print(format_table(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
