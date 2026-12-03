# Orchestrate progress

- Status: verifying
- Orchestrator: grok 4.6 high
- Executor: composer 2.5 high fast
- Verifier: grok 4.6 high (follow-up)
- Task: Public SilentSpeech lip-reading app (no audio)
- Acceptance commands:
  - `test -f pyproject.toml`
  - `pytest -q`
  - FastAPI TestClient `/health`, `/api/calibration`
  - `audio: false` in `silentspeech/static/app.js`; no sounddevice/pyaudio
  - `gh repo view --json url,isPrivate,nameWithOwner`
  - `python -m silentspeech --help`
- Last evidence:
  - command: `gh repo view --json url,isPrivate,nameWithOwner`
  - exit code: 0
  - output (tail): `{"isPrivate":false,"nameWithOwner":"404andrewtaylor/SilentSpeech","url":"https://github.com/404andrewtaylor/SilentSpeech"}`
  - command: `pytest -q`
  - exit code: 0
  - output (tail): `13 passed, 1 warning in 2.13s`
- Open items:
  - Optional ONNX download (`make download-model`); in progress if started
  - Live decode without weights is honest low-confidence CTC, not fake sentences
- Next command: `make download-model` then `python3 -m silentspeech`

## Secrets scan (verifier)

- No API keys, tokens, passwords, `.env`, Cursor keys, gh tokens, ntfy topics found in tree or history.
- Tracked dummy `data/calibration/profile.json` (test scores, no images) removed from index; gitignored.
- `.gitignore` expanded: env, credentials, calibration profiles, user recordings, weights, venv, media.
- `.orchestrate/plan.md` home path redacted in working tree (still in initial commit history; not a credential — no rewrite).
- Force-push: no.

## User recording

Record tab exists. Backend now saves MediaPipe mouth crops (not full-frame resize). User may record on-screen prompts after calibrate.
