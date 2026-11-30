#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "Creating .venv and installing requirements (first run only)…"
  python3 -m venv .venv
  .venv/bin/pip install --quiet --upgrade pip
  .venv/bin/pip install --quiet -r requirements.txt
fi

command -v tesseract >/dev/null || echo "warning: tesseract not installed — scanned pages will be skipped (brew install tesseract)"
curl -sf http://localhost:11434/api/tags >/dev/null || echo "warning: ollama not responding on :11434 — extraction and retrieval work, answering will not (ollama serve)"

exec .venv/bin/streamlit run olmocr_app.py
