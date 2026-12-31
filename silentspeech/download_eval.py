"""Download a modest GRID eval subset (research corpus, official Sheffield host)."""

from __future__ import annotations

import argparse
import sys
import tarfile
import zipfile
from pathlib import Path

import httpx

GRID_BASE = "https://spandh.dcs.shef.ac.uk/gridcorpus"
DEFAULT_TALKER = "s1"


def eval_root(base: Path | None = None) -> Path:
    return (base or Path("data/eval")) / "grid"


def download_grid(talker: str = DEFAULT_TALKER, dest: Path | None = None) -> Path:
    root = dest or eval_root()
    root.mkdir(parents=True, exist_ok=True)
    video_zip = root / f"{talker}.mpg_vcd.zip"
    align_tar = root / f"{talker}.align.tar"
    video_dir = root / "video" / talker
    align_dir = root / "align" / "align"
    urls = {
        video_zip: f"{GRID_BASE}/{talker}/video/{talker}.mpg_vcd.zip",
        align_tar: f"{GRID_BASE}/{talker}/align/{talker}.tar",
    }
    with httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0), follow_redirects=True) as client:
        for path, url in urls.items():
            if path.is_file() and path.stat().st_size > 1000:
                print(f"OK {path} (cached)")
                continue
            print(f"Downloading {url} -> {path}")
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with path.open("wb") as f:
                    for chunk in resp.iter_bytes(1 << 20):
                        f.write(chunk)
    if not video_dir.is_dir() or not any(video_dir.glob("*.mpg")):
        print(f"Extracting {video_zip}")
        with zipfile.ZipFile(video_zip) as zf:
            zf.extractall(root / "video")
    if not align_dir.is_dir() or not any(align_dir.glob("*.align")):
        print(f"Extracting {align_tar}")
        with tarfile.open(align_tar) as tf:
            tf.extractall(root / "align")
    n_vid = len(list((root / "video").rglob("*.mpg")))
    n_al = len(list((root / "align").rglob("*.align")))
    print(f"GRID {talker}: {n_vid} videos, {n_al} alignments under {root}")
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download GRID research eval clips")
    parser.add_argument("--talker", default=DEFAULT_TALKER)
    parser.add_argument("--dest", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        download_grid(args.talker, args.dest)
        return 0
    except Exception as exc:
        print(f"download_eval failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
