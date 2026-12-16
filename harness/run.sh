#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${AYESTAR_REPO:?set to the pinned Ayestar checkout}"
: "${OPENAI_API_KEY:?required}"
export AYESTAR_UNITS="${AYESTAR_UNITS:-16}"
export AYESTAR_BIN_DIR="$(mktemp -d)"
python=private/amb/.venv/bin/python
"$python" build.py "$AYESTAR_BIN_DIR"
for split in "$@"; do
    "$python" -u evaluate.py "$split"
done
