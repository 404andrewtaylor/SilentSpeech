# Orchestrate progress

- Status: executing
- Orchestrator: parent
- Executor: cursor-grok-4.6-high
- Task: Inventory recordings, fine-tune LipCTC, wire live silent decode
- Acceptance commands:
  - `git ls-files data/user models`
  - `curl -sS http://127.0.0.1:8765/api/recordings`
  - `python -m silentspeech.train --data data/user --epochs 20 --out models/user/checkpoint.pt`
  - `curl -sS http://127.0.0.1:8765/health`
- Last evidence:
  - command: inventory + dataset skip filter + pytest
  - exit code: 0
  - output (tail): 244 samples (mouth_crops.npy+metadata.json). Dropped 1 = v01 exclude+bad. Trainable 243 = 33 cards (v02–v34) + 210 passage-v1 sentences. No empty crops, no face-lost majority, no CTC length mismatch. Labels stay on-screen prompts. Live decode prefers loaded user checkpoint (pushed a78fc72). git ls-files data/user models = README/.gitkeep only.
- Open items:
  - Fine-tune 243 samples, 20 epochs, MPS
  - Restart launchctl silentspeech.local after checkpoint is written so /health user_checkpoint is true and live loads it
- Next command: `source .venv/bin/activate && python -m silentspeech.train --data data/user --epochs 20 --out models/user/checkpoint.pt`
