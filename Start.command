#!/bin/bash
# macOS: double-click this file.
cd "$(dirname "$0")" || exit 1
if [ -z "$PORT" ] && [ -f .env ]; then PORT="$(sed -n 's/^PORT=\([0-9][0-9]*\).*/\1/p' .env | tail -1)"; fi
PORT="${PORT:-8765}"
if curl -fsS "http://127.0.0.1:$PORT/model" >/dev/null 2>&1; then
    open "http://127.0.0.1:$PORT"; exit
fi
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv || exit 1; fi
.venv/bin/python -c 'import flask,pymupdf,rank_bm25,onnxruntime,requests,tokenizers' 2>/dev/null || .venv/bin/python -m pip install -r requirements.txt || exit 1
(while ! curl -fsS "http://127.0.0.1:$PORT/model" >/dev/null 2>&1; do sleep 1; done; open "http://127.0.0.1:$PORT") &
exec .venv/bin/python app.py
