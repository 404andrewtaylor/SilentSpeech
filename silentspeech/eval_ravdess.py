"""Offline visual eval on public RAVDESS talking-head speech clips.

RAVDESS speech video uses two fixed sentences only:
  01 kids are talking by the door
  02 dogs are sitting by the door
That is not ordinary open vocabulary. Report per-actor WER, not a single
Actor_01 number as product accuracy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from silentspeech.config import get_settings
from silentspeech.eval_public import crops_aligned, decode_crops, format_table, read_video_bgr_25fps
from silentspeech.inference.engine import load_vsr_engine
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


def actor_id_from_clip(sid: str, path: Path) -> str:
    parts = sid.split("-")
    if len(parts) >= 7 and parts[6].isdigit():
        return f"{int(parts[6]):02d}"
    for parent in path.parents:
        if parent.name.startswith("Actor_"):
            return parent.name.split("_", 1)[1]
    return "unk"


def list_ravdess_actors(root: Path) -> list[str]:
    actors = sorted({actor_id_from_clip(sid, path) for sid, _gold, path in list_ravdess_speech(root)})
    return [a for a in actors if a != "unk"]


def eval_ravdess(
    n: int = 60,
    root: Path | None = None,
    *,
    lm: str = "",
    actor: str = "",
    ckpt: Path | None = None,
    torch_pretrained: bool = False,
) -> dict:
    settings = get_settings()
    data_root = root or Path("data/eval/ravdess")
    clips = list_ravdess_speech(data_root)
    if actor:
        want = f"{int(actor):02d}"
        clips = [row for row in clips if actor_id_from_clip(row[0], row[2]) == want]
    if n > 0:
        clips = clips[:n]
    engine = load_vsr_engine(settings, ckpt=ckpt, torch_pretrained=torch_pretrained)
    if not engine.available:
        return {"ok": False, "error": "vsr_unavailable", "rows": []}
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
        "engine": getattr(engine, "engine_name", "onnx_vsr"),
        "aligned": True,
        "beam_size": 0,
        "lm": lm,
        "actor": actor,
        "n": len(rows),
        "wer": corpus_wer(golds, preds),
        "cer": corpus_cer(golds, preds),
        "rows": rows,
        "note": "RAVDESS speech is two fixed sentences, not ordinary open vocabulary",
    }


def eval_ravdess_per_actor(root: Path | None = None, *, lm: str = "", actors: list[str] | None = None) -> dict:
    data_root = root or Path("data/eval/ravdess")
    wanted = actors or list_ravdess_actors(data_root)
    per = []
    all_golds: list[str] = []
    all_preds: list[str] = []
    all_rows = []
    for actor in wanted:
        result = eval_ravdess(0, data_root, lm=lm, actor=actor)
        if not result.get("ok"):
            per.append({"actor": actor, "ok": False, "error": result.get("error")})
            continue
        per.append(
            {
                "actor": actor,
                "ok": True,
                "n": result["n"],
                "wer": result["wer"],
                "cer": result["cer"],
            }
        )
        all_rows.extend(result["rows"])
        all_golds.extend(row["gold"] for row in result["rows"])
        all_preds.extend(row["pred"] for row in result["rows"])
    if not all_rows:
        return {"ok": False, "error": f"no_ravdess_clips:{data_root}", "actors": per, "rows": []}
    return {
        "ok": True,
        "engine": "onnx_vsr",
        "aligned": True,
        "beam_size": 0,
        "lm": lm,
        "n": len(all_rows),
        "wer": corpus_wer(all_golds, all_preds),
        "cer": corpus_cer(all_golds, all_preds),
        "rows": all_rows,
        "actors": per,
        "note": "RAVDESS speech is two fixed sentences, not ordinary open vocabulary",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval Auto-AVSR on public RAVDESS speech videos")
    parser.add_argument("--n", type=int, default=0, help="Clip cap. 0 = all matching clips.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--lm", default="", choices=["", "english"])
    parser.add_argument("--actor", default="", help="Score one actor id, e.g. 01")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--torch-pretrained", action="store_true")
    parser.add_argument("--per-actor", action="store_true", help="Score every local actor and print per-actor WER")
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Download missing RAVDESS actors 01-24 one at a time before scoring",
    )
    parser.add_argument(
        "--delete-after",
        action="store_true",
        help="Delete an actor's extracted video after scoring to save disk",
    )
    args = parser.parse_args(argv)
    data_root = args.data or Path("data/eval/ravdess")
    if args.per_actor:
        actors = [f"{i:02d}" for i in range(1, 25)]
        per = []
        all_rows = []
        golds: list[str] = []
        preds: list[str] = []
        for actor in actors:
            actor_dir = data_root / f"Actor_{actor}"
            if args.download_missing and not (actor_dir.is_dir() and any(actor_dir.glob("02-01-*.mp4"))):
                from silentspeech.download_eval import download_ravdess

                download_ravdess(data_root, actors=(int(actor),))
            result = eval_ravdess(
                0,
                data_root,
                lm=args.lm,
                actor=actor,
                ckpt=args.ckpt,
                torch_pretrained=args.torch_pretrained,
            )
            if not result.get("ok"):
                print(f"actor {actor} SKIP {result.get('error')}", flush=True)
                per.append({"actor": actor, "ok": False, "error": result.get("error")})
                continue
            print(
                f"actor {actor} n={result['n']} WER={result['wer']:.3f} CER={result['cer']:.3f}",
                flush=True,
            )
            print(format_table(result), flush=True)
            per.append(result)
            all_rows.extend(result["rows"])
            golds.extend(row["gold"] for row in result["rows"])
            preds.extend(row["pred"] for row in result["rows"])
            if args.delete_after and actor_dir.is_dir():
                for mp4 in actor_dir.glob("*.mp4"):
                    mp4.unlink()
        if not all_rows:
            print("no_ravdess_clips", file=sys.stderr)
            return 2
        print("PER-ACTOR SUMMARY two-sentence RAVDESS, not ordinary speech", flush=True)
        for item in per:
            if item.get("ok"):
                print(
                    f"  actor {item.get('actor')} n={item['n']} WER={item['wer']:.3f} CER={item['cer']:.3f}",
                    flush=True,
                )
            else:
                print(f"  actor {item.get('actor')} FAIL {item.get('error')}", flush=True)
        print(
            f"ALL local actors n={len(all_rows)} WER={corpus_wer(golds, preds):.3f} "
            f"CER={corpus_cer(golds, preds):.3f}",
            flush=True,
        )
        return 0
    result = eval_ravdess(
        args.n,
        args.data,
        lm=args.lm,
        actor=args.actor,
        ckpt=args.ckpt,
        torch_pretrained=args.torch_pretrained,
    )
    if not result.get("ok"):
        print(result.get("error") or "eval failed", file=sys.stderr)
        return 2
    print("NOTE: RAVDESS speech is two fixed sentences, not ordinary open vocabulary", flush=True)
    print(format_table(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
