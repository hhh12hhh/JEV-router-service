#!/usr/bin/env bash
# Download autotrust/JEV-27B (~54 GB), including serve_decide.py and adapter_vllm/.
# Usage: bash scripts/download_model.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${JEV27_MODEL_DIR:-$ROOT/models/JEV-27B}"
PYTHON="${PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python not found: $PYTHON" >&2
  exit 1
fi

if ! "$PYTHON" -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "Installing huggingface_hub ..."
  "$PYTHON" -m pip install "huggingface_hub>=0.30"
fi

echo "Downloading autotrust/JEV-27B to $MODEL_DIR"
"$PYTHON" - "$MODEL_DIR" <<'PY'
import sys

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="autotrust/JEV-27B",
    local_dir=sys.argv[1],
    max_workers=8,
    ignore_patterns=["*.jpg", "assets/*", "reports/*"],
)
PY

for required in serve_decide.py calibration.json adapter_vllm/decision_head.json; do
  if [ ! -f "$MODEL_DIR/$required" ]; then
    echo "Missing $MODEL_DIR/$required -- the download did not complete." >&2
    exit 1
  fi
done

echo "Model ready: $MODEL_DIR"
echo "Set JEV27_MODEL_DIR=$MODEL_DIR in .env before running docker compose."
