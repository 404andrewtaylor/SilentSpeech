Public eval clips live here after `python -m silentspeech.download_eval`.

GRID audiovisual corpus (Cooke et al., 2006), University of Sheffield.
The corpus is freely available for research use. Do not commit videos,
alignments archives, or extracted frames.

Eval: `python -m silentspeech.eval_public --n 0 --seeds 0-9 --quiet-rows`
Held-out union: `python -m silentspeech.eval_public --heldout-union --seeds 0-9 --quiet-rows`
Do not quote GRID seed 0 alone. Report seeds 0-9 mean/std/min/max.
Train talker s2, if downloaded, lives under `data/eval/grid_train/` and is not the s1 eval set.
Unseen talker s3, if downloaded, lives under `data/eval/grid_s3/` and is not used in train.
Mix held-out WER 0.153 on GRID is **same-talker s1**. Unseen talker s3 HQ n=1000: ONNX WER 0.394, mix WER 0.130.
Score s3: `python -m silentspeech.eval_public --data data/eval/grid_s3 --n 0 --quiet-rows`

Alphabetical first-40 on talker s1 is all `bin blue...` and is not a fair
open-vocabulary sample. High-quality GRID video (720x576) is preferred when
present under `data/eval/grid/video_hq/`. Download with
`python -m silentspeech.download_eval --grid-hq`. Use `--vcd` to force
the 360x288 VCD files.

RAVDESS video-only speech (Zenodo 1188976, CC BY-NC-SA 4.0) under
`data/eval/ravdess/`. Speech clips are two fixed sentences, not ordinary
open vocabulary. Eval: `python -m silentspeech.eval_ravdess --actor 01` and `--actor 02` while only those actors are local.
`--per-actor` scores whatever actors are present; it is not a 01-24 result unless 03-24 are downloaded.

CREMA-D neutral talking-head sentences (public GitHub LFS media) under
`data/eval/cremad/`. This is a closed 12-sentence studio set.
Eval: `python -m silentspeech.eval_cremad --n 0 --split heldout`
Actors 1001-1070 are the train split. Actors 1071-1091 are held-out.
