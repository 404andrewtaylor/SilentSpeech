from pathlib import Path

from silentspeech.eval_public import list_grid_clips, parse_seeds, seed_summary, select_clips, transcript_from_align


def test_list_grid_clips_prefers_high_quality(tmp_path: Path):
    video = tmp_path / "video" / "s1"
    hq = tmp_path / "video_hq" / "s1"
    align = tmp_path / "align" / "align"
    video.mkdir(parents=True)
    hq.mkdir(parents=True)
    align.mkdir(parents=True)
    (video / "bbaf2n.mpg").write_bytes(b"vcd")
    (hq / "bbaf2n.mpg").write_bytes(b"hq")
    (align / "bbaf2n.align").write_text("0 1000 sil\n1000 2000 bin\n2000 3000 blue\n")
    rows = list_grid_clips(tmp_path)
    assert len(rows) == 1
    assert rows[0][0] == "bbaf2n"
    assert rows[0][2] == hq / "bbaf2n.mpg"
    vcd_rows = list_grid_clips(tmp_path, prefer_hq=False)
    assert vcd_rows[0][2] == video / "bbaf2n.mpg"


def test_select_clips_random_is_not_first_n():
    rows = [(f"id{i:03d}", f"gold {i}", Path(f"{i}.mpg")) for i in range(20)]
    first = select_clips(rows, 5, sample="first", seed=0)
    rnd = select_clips(rows, 5, sample="random", seed=0)
    assert [r[0] for r in first] == [f"id{i:03d}" for i in range(5)]
    assert [r[0] for r in rnd] != [r[0] for r in first]
    assert select_clips(rows, 5, sample="random", seed=0) == rnd


def test_transcript_from_align_skips_silence(tmp_path: Path):
    path = tmp_path / "x.align"
    path.write_text("0 100 sil\n100 200 bin\n200 300 sp\n300 400 now\n")
    assert transcript_from_align(path) == "bin now"


def test_parse_seeds_range_and_list():
    assert parse_seeds("0-9") == list(range(10))
    assert parse_seeds("0,2,5") == [0, 2, 5]


def test_seed_summary_reports_mean_min_max():
    pool = [(f"id{i:03d}", f"gold {i}", Path(f"{i}.mpg")) for i in range(20)]
    scored = {sid: {"pred": gold} for sid, gold, _ in pool}
    summary = seed_summary(pool, scored, n=5, seeds=[0, 1, 2])
    assert summary["n_seeds"] == 3
    assert summary["wer_mean"] == 0.0
    assert summary["wer_min"] == 0.0
    assert summary["wer_max"] == 0.0
