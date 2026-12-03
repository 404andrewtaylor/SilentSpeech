"""Decode user passage clips with the live pretrained VSR (ONNX)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from silentspeech.config import get_settings
from silentspeech.data.dataset import is_passage_meta, sample_skip_reason
from silentspeech.inference.onnx_vsr import OnnxVsrEngine
from silentspeech.inference.vsr_adapter import adapter_use_live, load_adapter
from silentspeech.train import related_to_label


def iter_passage_clips(data_dir: Path) -> list[tuple[str, str, Path]]:
    rows: list[tuple[str, str, Path]] = []
    if not data_dir.is_dir():
        return rows
    for meta_path in sorted(data_dir.glob("*/metadata.json")):
        data = json.loads(meta_path.read_text())
        crops = meta_path.parent / "mouth_crops.npy"
        if not is_passage_meta(data):
            continue
        reason = sample_skip_reason(data, crops)
        if reason:
            continue
        gold = (data.get("transcript") or "").strip()
        rows.append((meta_path.parent.name, gold, crops))
    return rows


def decode_clip(engine: OnnxVsrEngine, crops: Path, adapter=None) -> tuple[str, float, int]:
    arr = np.load(crops)
    frames = [f.astype(np.uint8) for f in arr]
    vid = engine.encode_window(frames)
    text, conf = engine.infer(vid, adapter=adapter)
    return text, conf, len(frames)


def eval_passages(
    n: int = 10,
    data_dir: Path | None = None,
    *,
    use_adapter: bool | None = None,
    adapter_path: Path | None = None,
) -> dict:
    settings = get_settings()
    root = data_dir or settings.data_dir
    engine = OnnxVsrEngine(settings)
    if not engine.available:
        return {"ok": False, "error": "onnx_unavailable", "rows": []}
    adapter = None
    adapter_on = False
    adapter_pt = adapter_path or settings.vsr_adapter
    if use_adapter is True or (use_adapter is None and adapter_use_live(adapter_pt)):
        if adapter_pt.is_file():
            adapter = load_adapter(adapter_pt)
            adapter_on = True
    clips = iter_passage_clips(root)[: max(1, n)]
    rows = []
    related = 0
    for sid, gold, crops in clips:
        pred, conf, t = decode_clip(engine, crops, adapter=adapter)
        ok = related_to_label(gold, pred)
        related += int(ok)
        rows.append(
            {
                "id": sid,
                "t": t,
                "gold": gold,
                "pred": pred,
                "conf": conf,
                "related": ok,
            }
        )
    return {
        "ok": True,
        "engine": "onnx_vsr_adapter" if adapter_on else "onnx_vsr",
        "n": len(rows),
        "related": related,
        "rows": rows,
    }


def format_table(result: dict) -> str:
    lines = [
        f"engine={result.get('engine')} related={result.get('related')}/{result.get('n')}",
        f"{'rel':<4} {'T':>4}  gold / pred",
    ]
    for row in result.get("rows") or []:
        mark = "OK" if row["related"] else "  "
        lines.append(f"{mark:<4} {row['t']:>4}  GOLD {row['gold']}")
        lines.append(f"{'':4} {'':>4}  PRED {row['pred']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval pretrained visual CTC on user passages")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--adapter", action="store_true", help="Force-apply vsr_adapter even if use_live is false")
    parser.add_argument("--no-adapter", action="store_true")
    args = parser.parse_args(argv)
    use_adapter: bool | None
    if args.no_adapter:
        use_adapter = False
    elif args.adapter:
        use_adapter = True
    else:
        use_adapter = None
    result = eval_passages(args.n, args.data, use_adapter=use_adapter)
    if not result.get("ok"):
        print(result.get("error") or "eval failed", file=sys.stderr)
        return 2
    print(format_table(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
