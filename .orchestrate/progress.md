# Orchestrate progress

- Status: done
- Orchestrator: (not named)
- Executor: current
- Verifier: (not named)
- Task: Root-cause and fix face-not-visible; mirror preview only; live face-status; pytest; restart server
- Acceptance commands:
  - `pytest -q`
  - Restart `python3 -m silentspeech` on 8765
- Last evidence:
  - command: `pytest -q`
  - exit code: 0
  - output (tail): 26 passed, 1 warning in 3.04s
  - health: `face_landmarker: true`
  - server: Uvicorn running on http://127.0.0.1:8765
  - preview CSS: `matrix(-1, 0, 0, 1, 0, 0)` (scaleX -1)
- Open items: none
- Next command: none
