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


RAVDESS_URL = (
    "https://zenodo.org/api/records/1188976/files/Video_Speech_Actor_01.zip/content"
)
LM_URL = "https://www.openslr.org/resources/11/3-gram.pruned.1e-7.arpa.gz"


def download_ravdess(dest: Path | None = None) -> Path:
    root = dest or Path("data/eval/ravdess")
    root.mkdir(parents=True, exist_ok=True)
    if any(root.rglob("02-01-*.mp4")):
        print(f"OK RAVDESS clips under {root}")
        return root
    zip_path = root / "Video_Speech_Actor_01.zip"
    print(f"Downloading {RAVDESS_URL} -> {zip_path}")
    with httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0), follow_redirects=True) as client:
        with client.stream("GET", RAVDESS_URL, headers={"User-Agent": "SilentSpeechResearch/1.0"}) as resp:
            resp.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in resp.iter_bytes(1 << 20):
                    f.write(chunk)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(root)
    zip_path.unlink(missing_ok=True)
    n = len(list(root.rglob("02-01-*.mp4")))
    print(f"RAVDESS actor 01: {n} video-only speech clips under {root}")
    return root


def download_lm(dest: Path | None = None) -> Path:
    root = dest or Path("models/lm")
    root.mkdir(parents=True, exist_ok=True)
    gz = root / "3-gram.pruned.1e-7.arpa.gz"
    arpa = root / "3-gram.pruned.1e-7.arpa"
    if arpa.is_file() or gz.is_file():
        print(f"OK LM under {root}")
        return arpa if arpa.is_file() else gz
    print(f"Downloading {LM_URL} -> {gz}")
    with httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0), follow_redirects=True) as client:
        with client.stream("GET", LM_URL) as resp:
            resp.raise_for_status()
            with gz.open("wb") as f:
                for chunk in resp.iter_bytes(1 << 20):
                    f.write(chunk)
    return gz


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download GRID research eval clips")
    parser.add_argument("--talker", default=DEFAULT_TALKER)
    parser.add_argument("--dest", type=Path, default=None)
    parser.add_argument("--ravdess", action="store_true", help="Also download RAVDESS actor 01 speech video")
    parser.add_argument("--lm", action="store_true", help="Download LibriSpeech 3-gram ARPA")
    args = parser.parse_args(argv)
    try:
        download_grid(args.talker, args.dest)
        if args.ravdess:
            download_ravdess()
        if args.lm:
            download_lm()
        return 0
    except Exception as exc:
        print(f"download_eval failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
