from pathlib import Path

from silentspeech.eval_cremad import SENTENCES, list_cremad_clips


def test_cremad_sentence_map():
    assert SENTENCES["IEO"] == "it's eleven o'clock"
    assert SENTENCES["DFA"] == "don't forget a jacket"
    assert len(SENTENCES) == 12


def test_list_cremad_clips_reads_neutral_names(tmp_path: Path):
    (tmp_path / "1001_IEO_NEU_XX.flv").write_bytes(b"not-a-real-video")
    (tmp_path / "1001_IEO_ANG_XX.flv").write_bytes(b"skip-emotion")
    rows = list_cremad_clips(tmp_path)
    assert len(rows) == 1
    assert rows[0][1] == "it's eleven o'clock"
