"""Offline visual eval on public CREMA-D talking-head sentences."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from silentspeech.config import get_settings
from silentspeech.eval_public import crops_aligned, decode_crops, format_table, read_video_bgr_25fps
from silentspeech.inference.engine import load_vsr_engine
from silentspeech.metrics import cer, corpus_cer, corpus_wer, wer
from silentspeech.vision.landmarks import FaceLandmarkRunner

# Official CREMA-D sentence codes. Neutral talking heads, ordinary English.
SENTENCES = {
    "IEO": "it's eleven o'clock",
    "TIE": "that is exactly what happened",
    "IOM": "i'm on my way to the meeting",
    "IWW": "i wonder what this is about",
    "TAI": "the airplane is almost full",
    "MTI": "maybe tomorrow it will be cold",
    "IWL": "i would like a new alarm clock",
    "ITH": "i think i have a doctor's appointment",
    "DFA": "don't forget a jacket",
    "ITS": "i think i've seen this before",
    "TSI": "the surface is slick",
    "WSI": "we'll stop in a couple of minutes",
}


def list_cremad_clips(root: Path) -> list[tuple[str, str, Path]]:
    rows: list[tuple[str, str, Path]] = []
    for path in sorted(root.glob("*_NEU_XX.flv")):
        parts = path.stem.split("_")
        if len(parts) < 2:
            continue
        gold = SENTENCES.get(parts[1])
        if not gold:
            continue
        rows.append((path.stem, gold, path))
    return rows


def eval_cremad(
    n: int = 48,
    root: Path | None = None,
    *,
    lm: str = "",
    split: str = "all",
    ckpt: Path | None = None,
    torch_pretrained: bool = False,
) -> dict:
    settings = get_settings()
    data_root = root or Path("data/eval/cremad")
    clips = list_cremad_clips(data_root)
    if split == "heldout":
        clips = [row for row in clips if int(row[0].split("_", 1)[0]) >= 1071]
    elif split == "train":
        clips = [row for row in clips if int(row[0].split("_", 1)[0]) <= 1070]
    if n > 0:
        clips = clips[:n]
    engine = load_vsr_engine(settings, ckpt=ckpt, torch_pretrained=torch_pretrained)
    if not engine.available:
        return {"ok": False, "error": "vsr_unavailable", "rows": []}
    if not clips:
        return {"ok": False, "error": f"no_cremad_clips:{data_root}", "rows": []}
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
        "engine": getattr(engine, "engine_name", "onnx_vsr"),
        "aligned": True,
        "beam_size": 0,
        "lm": lm,
        "split": split,
        "n": len(rows),
        "wer": corpus_wer(golds, preds),
        "cer": corpus_cer(golds, preds),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval Auto-AVSR on public CREMA-D neutral sentences")
    parser.add_argument("--n", type=int, default=0, help="Clip cap. 0 = all local neutral clips.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--lm", default="", choices=["", "english"])
    parser.add_argument("--split", default="all", choices=["all", "train", "heldout"])
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--torch-pretrained", action="store_true")
    args = parser.parse_args(argv)
    result = eval_cremad(
        args.n,
        args.data,
        lm=args.lm,
        split=args.split,
        ckpt=args.ckpt,
        torch_pretrained=args.torch_pretrained,
    )
    if not result.get("ok"):
        print(result.get("error") or "eval failed", file=sys.stderr)
        return 2
    print(format_table(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
