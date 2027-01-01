Public eval clips live here after `python -m silentspeech.download_eval`.

GRID audiovisual corpus (Cooke et al., 2006), University of Sheffield.
The corpus is freely available for research use. Do not commit videos,
alignments archives, or extracted frames.

Eval: `python -m silentspeech.eval_public --n 40 --sample random --seed 0`
Held-out union: `python -m silentspeech.eval_public --heldout-union --seeds 0-9 --quiet-rows`
Train talker s2, if downloaded, lives under `data/eval/grid_train/` and is not the s1 eval set.

Alphabetical first-40 on talker s1 is all `bin blue...` and is not a fair
open-vocabulary sample. High-quality GRID video (720x576) is preferred when
present under `data/eval/grid/video_hq/`. Download with
`python -m silentspeech.download_eval --grid-hq`. Use `--vcd` to force
the 360x288 VCD files.

RAVDESS video-only speech (Zenodo 1188976, CC BY-NC-SA 4.0) under
`data/eval/ravdess/`. Speech clips are two fixed sentences, not ordinary
open vocabulary. Eval: `python -m silentspeech.eval_ravdess --per-actor`

CREMA-D neutral talking-head sentences (public GitHub LFS media) under
`data/eval/cremad/`. This is a closed 12-sentence studio set.
Eval: `python -m silentspeech.eval_cremad --n 0`
