.PHONY: download-model install test run eval-vsr

install:
	python3 -m pip install -e ".[dev]"

download-model:
	python3 -m silentspeech.download_model

test:
	pytest -q

eval-vsr:
	python3 -m silentspeech.eval_vsr --n 10

run:
	python3 -m silentspeech