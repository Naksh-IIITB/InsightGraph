#!/usr/bin/env bash
# InsightGraph launcher (macOS / Linux)
# Auto-creates a virtual environment, installs dependencies, ensures the local
# Ollama models are present, then starts the Streamlit app.
set -euo pipefail

cd "$(dirname "$0")"

if command -v python3.11 >/dev/null 2>&1; then
  PY=python3.11
else
  PY=python3
fi
LLM_MODEL="llama3.1:8b"
EMBED_MODEL="nomic-embed-text"

echo "==> InsightGraph setup"

# 1. Python check
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "ERROR: Python 3.11+ is not installed. Install Python 3.11+ and re-run." >&2
  exit 1
fi
if ! "$PY" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "ERROR: InsightGraph requires Python 3.11+. Found: $("$PY" --version)" >&2
  exit 1
fi

# 2. Virtual environment + dependencies
if [ ! -d ".venv" ]; then
  echo "==> Creating virtual environment (.venv)"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
echo "==> Installing dependencies"
python -m pip install --upgrade pip >/dev/null
python -m pip install -r requirements.txt

# 3. Ollama check + model pull
if ! command -v ollama >/dev/null 2>&1; then
  echo ""
  echo "ERROR: Ollama is not installed. InsightGraph runs fully offline on a" >&2
  echo "       local Ollama server. Install it from https://ollama.com/download" >&2
  echo "       then re-run this script." >&2
  exit 1
fi

# Make sure the Ollama server is up (start it in the background if not).
if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "==> Starting Ollama server"
  ollama serve >/dev/null 2>&1 &
  for _ in $(seq 1 30); do
    curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
    sleep 1
  done
fi

echo "==> Ensuring local models are present (first run downloads them)"
ollama pull "$LLM_MODEL"
ollama pull "$EMBED_MODEL"

# 4. Launch
echo ""
echo "==> Starting InsightGraph at http://localhost:8501"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}."
exec streamlit run insightgraph/ui/app.py
