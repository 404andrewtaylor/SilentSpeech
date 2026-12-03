#!/usr/bin/env bash
# Detached SilentSpeech server (survives the launching shell).
# Usage: scripts/run_server.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV_PY="${ROOT}/.venv/bin/python3"
HOST="${SILENTSPEECH_HOST:-127.0.0.1}"
PORT="${SILENTSPEECH_PORT:-8765}"
LOG="${SILENTSPEECH_LOG:-/tmp/silentspeech-server.log}"
PIDFILE="${SILENTSPEECH_PIDFILE:-/tmp/silentspeech-server.pid}"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Missing venv python: $VENV_PY" >&2
  exit 1
fi

if [[ -f "$PIDFILE" ]]; then
  oldpid="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "${oldpid}" ]] && kill -0 "$oldpid" 2>/dev/null; then
    if curl -sf -m 2 "http://${HOST}:${PORT}/health" >/dev/null; then
      echo "Already running pid=${oldpid} http://${HOST}:${PORT}/"
      exit 0
    fi
  fi
fi

cd "$ROOT"
# Double-fork + setsid so PPID becomes 1/launchd; nohup as belt-and-suspenders.
# macOS has no setsid(1); Python os.setsid() is the portable equivalent.
nohup "$VENV_PY" - "$VENV_PY" "$HOST" "$PORT" "$LOG" "$PIDFILE" "$ROOT" <<'PY' >/dev/null 2>&1 &
import os, sys, time

python, host, port, log, pidfile, root = sys.argv[1:]

pid = os.fork()
if pid > 0:
    # Intermediate child is waited on so the shell's background job can exit.
    os.waitpid(pid, 0)
    sys.exit(0)

os.setsid()
os.umask(0)

pid2 = os.fork()
if pid2 > 0:
    sys.exit(0)

os.chdir(root)

# stdin from /dev/null; stdout/stderr to the log
devnull = os.open(os.devnull, os.O_RDWR)
os.dup2(devnull, 0)
logfd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
os.dup2(logfd, 1)
os.dup2(logfd, 2)
if devnull > 2:
    os.close(devnull)
if logfd > 2:
    os.close(logfd)

with open(pidfile, "w") as f:
    f.write(str(os.getpid()))

os.execv(python, [python, "-m", "silentspeech", "--host", host, "--port", port])
PY
disown -h 2>/dev/null || true

# Wait for the grandchild to bind
for _ in $(seq 1 40); do
  if curl -sf -m 1 "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    echo "Started pid=${pid:-?} http://${HOST}:${PORT}/  log=${LOG}"
    exit 0
  fi
  sleep 0.25
done

echo "Server did not become healthy. Tail of ${LOG}:" >&2
tail -n 40 "$LOG" >&2 || true
exit 1
