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
GRID_HQ_PARTS = (
    "{talker}.mpg_6000.part1.tar",
    "{talker}.mpg_6000.part2.tar",
)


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


def download_grid_hq(talker: str = DEFAULT_TALKER, dest: Path | None = None, *, limit: int = 0) -> Path:
    """Download GRID high-quality 720x576 video and extract clips.

    Sheffield publishes two video qualities: VCD 360x288 and high 720x576.
    limit=0 extracts every clip in both tar parts so random eval is possible.
    """
    root = dest or eval_root()
    hq_dir = root / "video_hq" / talker
    hq_dir.mkdir(parents=True, exist_ok=True)
    existing = list(hq_dir.glob("*.mpg"))
    if limit and len(existing) >= limit:
        print(f"OK GRID HQ {talker}: {len(existing)} clips under {hq_dir}")
        return hq_dir
    if not limit and len(existing) >= 900:
        print(f"OK GRID HQ {talker}: {len(existing)} clips under {hq_dir}")
        return hq_dir
    n = 0
    tar_dir = root / "hq"
    tar_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0), follow_redirects=True) as client:
        for part in GRID_HQ_PARTS:
            tar_path = tar_dir / part.format(talker=talker)
            url = f"{GRID_BASE}/{talker}/video/{part.format(talker=talker)}"
            if not tar_path.is_file() or tar_path.stat().st_size < 1000:
                print(f"Downloading {url} -> {tar_path}")
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tar_path.open("wb") as f:
                        for chunk in resp.iter_bytes(1 << 20):
                            f.write(chunk)
            print(f"Extracting {tar_path} -> {hq_dir}")
            with tarfile.open(tar_path) as tf:
                for member in tf.getmembers():
                    if not member.isfile() or not member.name.endswith(".mpg"):
                        continue
                    dest_path = hq_dir / Path(member.name).name
                    if dest_path.is_file() and dest_path.stat().st_size > 1000:
                        n += 1
                        continue
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    dest_path.write_bytes(src.read())
                    n += 1
                    if limit and len(list(hq_dir.glob("*.mpg"))) >= limit:
                        break
            if limit and len(list(hq_dir.glob("*.mpg"))) >= limit:
                break
    print(f"GRID HQ {talker}: {len(list(hq_dir.glob('*.mpg')))} clips under {hq_dir}")
    return hq_dir


def ravdess_actor_url(actor: int) -> str:
    return (
        "https://zenodo.org/api/records/1188976/files/"
        f"Video_Speech_Actor_{actor:02d}.zip/content"
    )


LM_URL = "https://www.openslr.org/resources/11/3-gram.pruned.1e-7.arpa.gz"
CREMAD_SENTS = (
    "IEO",
    "TIE",
    "IOM",
    "IWW",
    "TAI",
    "MTI",
    "IWL",
    "ITH",
    "DFA",
    "ITS",
    "TSI",
    "WSI",
)
CREMAD_MEDIA = (
    "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash"
)


def download_ravdess(dest: Path | None = None, actors: tuple[int, ...] = (1,)) -> Path:
    root = dest or Path("data/eval/ravdess")
    root.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "SilentSpeechResearch/1.0"}
    with httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0), follow_redirects=True) as client:
        for actor in actors:
            actor_dir = root / f"Actor_{actor:02d}"
            if actor_dir.is_dir() and any(actor_dir.glob("02-01-*.mp4")):
                print(f"OK RAVDESS actor {actor:02d} clips under {actor_dir}")
                continue
            url = ravdess_actor_url(actor)
            zip_path = root / f"Video_Speech_Actor_{actor:02d}.zip"
            print(f"Downloading {url} -> {zip_path}")
            with client.stream("GET", url, headers=headers) as resp:
                resp.raise_for_status()
                with zip_path.open("wb") as f:
                    for chunk in resp.iter_bytes(1 << 20):
                        f.write(chunk)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(root)
            zip_path.unlink(missing_ok=True)
            n = len(list(actor_dir.glob("02-01-*.mp4"))) if actor_dir.is_dir() else 0
            print(f"RAVDESS actor {actor:02d}: {n} video-only speech clips under {root}")
    return root


def download_cremad(
    dest: Path | None = None,
    actors: tuple[str, ...] = ("1001", "1002", "1003", "1004"),
) -> Path:
    """Download CREMA-D neutral talking-head FLVs from the public GitHub LFS media host."""
    root = dest or Path("data/eval/cremad")
    root.mkdir(parents=True, exist_ok=True)
    ok = 0
    missing = 0
    with httpx.Client(timeout=httpx.Timeout(120.0, connect=30.0), follow_redirects=True) as client:
        for actor in actors:
            for sent in CREMAD_SENTS:
                name = f"{actor}_{sent}_NEU_XX.flv"
                path = root / name
                if path.is_file() and path.stat().st_size > 1000:
                    ok += 1
                    continue
                url = f"{CREMAD_MEDIA}/{name}"
                resp = client.get(url)
                if resp.status_code == 404 or len(resp.content) < 1000:
                    missing += 1
                    print(f"skip {name} ({resp.status_code})")
                    continue
                resp.raise_for_status()
                path.write_bytes(resp.content)
                ok += 1
    print(f"CREMA-D neutral clips: {ok} present, {missing} missing under {root}")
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
    parser.add_argument(
        "--ravdess-actors",
        default="",
        help="Comma-separated RAVDESS actor ids to download, e.g. 1,2",
    )
    parser.add_argument("--grid-hq", action="store_true", help="Download GRID high-quality 720x576 part1")
    parser.add_argument("--cremad", action="store_true", help="Download CREMA-D neutral talking-head clips")
    parser.add_argument("--lm", action="store_true", help="Download LibriSpeech 3-gram ARPA")
    args = parser.parse_args(argv)
    try:
        download_grid(args.talker, args.dest)
        if args.grid_hq:
            download_grid_hq(args.talker, args.dest)
        if args.ravdess or args.ravdess_actors:
            actors = (1,)
            if args.ravdess_actors:
                actors = tuple(int(x) for x in args.ravdess_actors.split(",") if x.strip())
            download_ravdess(actors=actors)
        if args.cremad:
            download_cremad()
        if args.lm:
            download_lm()
        return 0
    except Exception as exc:
        print(f"download_eval failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
