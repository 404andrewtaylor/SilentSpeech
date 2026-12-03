.PHONY: download-model install test run

install:
	python3 -m pip install -e ".[dev]"

download-model:
	python3 -m silentspeech.download_model

test:
	pytest -q

run:
	python3 -m silentspeech