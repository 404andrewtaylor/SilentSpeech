from pathlib import Path

from silentspeech.eval_ravdess import STATEMENTS, actor_id_from_clip, list_ravdess_actors, list_ravdess_speech


def test_ravdess_statement_map():
    assert STATEMENTS["01"] == "kids are talking by the door"
    assert STATEMENTS["02"] == "dogs are sitting by the door"


def test_list_ravdess_speech_reads_video_only_names(tmp_path: Path):
    actor = tmp_path / "Actor_01"
    actor.mkdir()
    (actor / "02-01-01-01-01-01-01.mp4").write_bytes(b"not-a-real-video")
    (actor / "01-01-01-01-01-01-01.mp4").write_bytes(b"av-skip")
    actor2 = tmp_path / "Actor_02"
    actor2.mkdir()
    (actor2 / "02-01-01-01-01-01-02.mp4").write_bytes(b"not-a-real-video")
    rows = list_ravdess_speech(tmp_path)
    assert len(rows) == 2
    assert rows[0][1] == "kids are talking by the door"
    assert actor_id_from_clip(rows[0][0], rows[0][2]) == "01"
    assert list_ravdess_actors(tmp_path) == ["01", "02"]
