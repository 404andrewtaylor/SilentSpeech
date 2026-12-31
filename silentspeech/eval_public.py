"""Offline visual speech eval on public GRID clips (WER/CER)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from silentspeech.config import get_settings
from silentspeech.inference.onnx_vsr import OnnxVsrEngine
from silentspeech.metrics import cer, corpus_cer, corpus_wer, wer
from silentspeech.vision.align import align_clip_96
from silentspeech.vision.landmarks import FaceLandmarkRunner
from silentspeech.vision.roi import crop_mouth_gray, stable_lower_face_roi


def transcript_from_align(path: Path) -> str:
    words: list[str] = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        word = parts[2].strip().lower()
        if word in {"sil", "sp", ""}:
            continue
        words.append(word)
    return " ".join(words)


def list_grid_clips(root: Path) -> list[tuple[str, str, Path]]:
    rows: list[tuple[str, str, Path]] = []
    videos = sorted(root.rglob("*.mpg"))
    aligns = {p.stem: p for p in root.rglob("*.align")}
    for vid in videos:
        align = aligns.get(vid.stem)
        if align is None:
            continue
        gold = transcript_from_align(align)
        if not gold:
            continue
        rows.append((vid.stem, gold, vid))
    return rows


def read_video_bgr_25fps(path: Path) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames: list[np.ndarray] = []
    raw: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw.append(frame)
    cap.release()
    if not raw:
        return []
    if src_fps <= 1.0:
        src_fps = 25.0
    # Resample to 25 fps by nearest source frame.
    duration = len(raw) / src_fps
    n_out = max(1, int(round(duration * 25.0)))
    for i in range(n_out):
        src_i = min(len(raw) - 1, int(round(i * src_fps / 25.0)))
        frames.append(raw[src_i])
    return frames


def crops_aligned(runner: FaceLandmarkRunner, frames: list[np.ndarray]) -> list[np.ndarray]:
    landmarks: list[np.ndarray | None] = []
    for frame in frames:
        lf = runner.process_bgr(frame)
        landmarks.append(lf.landmarks_xy)
    return align_clip_96(frames, landmarks)


def crops_unaligned(runner: FaceLandmarkRunner, frames: list[np.ndarray]) -> list[np.ndarray]:
    settings = runner.settings
    out: list[np.ndarray] = []
    last = np.zeros((settings.mouth_size, settings.mouth_size), dtype=np.uint8)
    for frame in frames:
        lf = runner.process_bgr(frame)
        if lf.landmarks_xy is None:
            out.append(last)
            continue
        h, w = frame.shape[:2]
        roi = stable_lower_face_roi(lf.landmarks_xy, w, h, settings.mouth_indices)
        if roi is None:
            out.append(last)
            continue
        last = crop_mouth_gray(frame, roi, settings.mouth_size)
        out.append(last)
    return out


def decode_crops(
    engine: OnnxVsrEngine,
    crops: list[np.ndarray],
    *,
    lm: str = "",
) -> tuple[str, float]:
    vid = engine.encode_window(crops)
    if lm == "grid":
        log_probs = engine.log_probs(vid)
        if log_probs is None:
            return "", 0.0
        from silentspeech.inference.decoder import decode_avsr_tokens, greedy_ctc
        from silentspeech.inference.grid_lm import decode_grid_ctc

        greedy = decode_avsr_tokens(greedy_ctc(log_probs), engine.settings.tokens_json)
        text = decode_grid_ctc(log_probs, engine.settings.tokens_json, greedy_text=greedy)
        conf = float(np.exp(log_probs.max(axis=-1).mean())) if log_probs.size else 0.0
        return text, min(1.0, conf)
    if lm == "english":
        log_probs = engine.log_probs(vid)
        if log_probs is None:
            return "", 0.0
        from silentspeech.inference.decoder import decode_avsr_tokens, greedy_ctc
        from silentspeech.inference.english_lm import decode_english_ctc

        greedy = decode_avsr_tokens(greedy_ctc(log_probs), engine.settings.tokens_json)
        text = decode_english_ctc(
            log_probs,
            engine.settings.tokens_json,
            greedy_text=greedy,
        )
        conf = float(np.exp(log_probs.max(axis=-1).mean())) if log_probs.size else 0.0
        return text, min(1.0, conf)
    return engine.infer(vid, adapter=None)


def eval_grid(
    n: int = 40,
    root: Path | None = None,
    *,
    aligned: bool = True,
    beam_size: int = 0,
    lm: str = "",
) -> dict:
    settings = get_settings()
    if beam_size:
        settings.beam_size = beam_size
    data_root = root or Path("data/eval/grid")
    clips = list_grid_clips(data_root)[: max(1, n)]
    engine = OnnxVsrEngine(settings)
    if not engine.available:
        return {"ok": False, "error": "onnx_unavailable", "rows": []}
    if not clips:
        return {"ok": False, "error": f"no_grid_clips:{data_root}", "rows": []}
    runner = FaceLandmarkRunner(settings)
    rows = []
    golds: list[str] = []
    preds: list[str] = []
    for sid, gold, path in clips:
        frames = read_video_bgr_25fps(path)
        if aligned:
            crops = crops_aligned(runner, frames)
        else:
            crops = crops_unaligned(runner, frames)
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
        "aligned": aligned,
        "beam_size": beam_size,
        "lm": lm,
        "n": len(rows),
        "wer": corpus_wer(golds, preds),
        "cer": corpus_cer(golds, preds),
        "rows": rows,
    }


def format_table(result: dict) -> str:
    lines = [
        (
            f"engine={result.get('engine')} aligned={result.get('aligned')} "
            f"beam={result.get('beam_size')} lm={result.get('lm') or '-'} n={result.get('n')} "
            f"WER={result.get('wer'):.3f} CER={result.get('cer'):.3f}"
        ),
        f"{'WER':>6} {'CER':>6} {'T':>4}  gold / pred",
    ]
    for row in result.get("rows") or []:
        lines.append(f"{row['wer']:6.2f} {row['cer']:6.2f} {row['t']:4d}  GOLD {row['gold']}")
        lines.append(f"{'':6} {'':6} {'':4}  PRED {row['pred']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval Auto-AVSR on public GRID clips")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--unaligned", action="store_true")
    parser.add_argument("--beam", type=int, default=0)
    parser.add_argument(
        "--lm",
        default="",
        choices=["", "grid", "english"],
        help="Optional language model. 'grid' is GRID grammar. 'english' is a public 3-gram LM.",
    )
    args = parser.parse_args(argv)
    result = eval_grid(
        args.n,
        args.data,
        aligned=not args.unaligned,
        beam_size=args.beam,
        lm=args.lm,
    )
    if not result.get("ok"):
        print(result.get("error") or "eval failed", file=sys.stderr)
        return 2
    print(format_table(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
