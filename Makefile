.PHONY: download-model download-eval install test run eval-vsr eval-public eval-ravdess eval-cremad

install:
	python3 -m pip install -e ".[dev]"

download-model:
	python3 -m silentspeech.download_model

test:
	pytest -q

download-eval:
	python3 -m silentspeech.download_eval

eval-vsr:
	python3 -m silentspeech.eval_vsr --n 10

eval-public:
	python3 -m silentspeech.eval_public --n 0 --seeds 0-9 --quiet-rows

eval-public-seed0:
	python3 -m silentspeech.eval_public --n 40 --sample random --seed 0

eval-public-grid-lm:
	python3 -m silentspeech.eval_public --n 40 --sample random --seed 0 --lm grid

eval-ravdess:
	python3 -m silentspeech.eval_ravdess --per-actor

eval-cremad:
	python3 -m silentspeech.eval_cremad --n 0 --split heldout

run:
	python3 -m silentspeech
