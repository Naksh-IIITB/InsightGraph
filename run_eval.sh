#!/usr/bin/env bash
# Runs the gold Q&A evaluation and saves results/gold_qa.json (macOS / Linux).
# Downloads the models (about 5 GB) only if they are missing.
set -euo pipefail
cd "$(dirname "$0")"

command -v ollama >/dev/null 2>&1 || { echo "Install Ollama first: https://ollama.com/download" >&2; exit 1; }
PY=$(command -v python3.11 || command -v python3.12 || command -v python3)
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is needed." >&2; exit 1; }

[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install -q -r requirements.txt

if ! curl -sf http://localhost:11434/api/tags >/dev/null; then
  ollama serve >/dev/null 2>&1 &
  OLLAMA_PID=$!
  trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT   # leave nothing running
  for _ in $(seq 1 30); do curl -sf http://localhost:11434/api/tags >/dev/null && break; sleep 1; done
fi
for model in llama3.1:8b nomic-embed-text; do
  ollama show "$model" >/dev/null 2>&1 || ollama pull "$model"
done
python tests/eval/gold_qa.py
