# Orchestrate progress

- Status: done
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
  - command: `make download-model`
  - exit code: 0
  - output (tail): `Downloaded: {'lipread_ctc.int8.onnx': ..., 'tokens.json': ...}` SHA256 matched; health `onnx_model: true`
  - command: `git push origin HEAD`
  - exit code: 0
  - output (tail): `5ebca5d..1236ff3  HEAD -> main` (no force)
- Open items: none
- Next command: `python3 -m silentspeech` then open http://127.0.0.1:8765

## Secrets scan (verifier)

- No API keys, tokens, passwords, `.env`, Cursor keys, gh tokens, ntfy topics found in tree or history.
- Dummy `data/calibration/profile.json` (test scores, no images) removed from index in `1236ff3`; gitignored. Still present in initial commit `5ebca5d` history (not a credential; no rewrite).
- `.gitignore` covers env, credentials, calibration profiles, user recordings, weights, venv, media.
- Force-push: no.

## User recording

YES — Record tab exists; backend saves MediaPipe 96×96 mouth crops + metadata under `data/user/` (gitignored, `video_only`, no audio). Calibrate first, then Record.
