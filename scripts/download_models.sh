#!/usr/bin/env bash
# Download every local JEV decision model used by docker-compose.yml.
# Usage: bash scripts/download_models.sh [jev27|knowline|openjev|glide|all]
#
# Sizes: JEV-27B ~54 GB, KnowLine-26B ~52 GB, OpenJev-1.1 ~55 GB,
# GLiDE-27B ~52 GB.  Pass HF_TOKEN when the Hub requires authentication.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TARGET="${1:-all}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python not found: $PYTHON" >&2
  exit 1
fi

if ! "$PYTHON" -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "Installing huggingface_hub ..."
  "$PYTHON" -m pip install "huggingface_hub>=0.30"
fi

download() {
  local repo="$1" dir="$2" ignore="$3"
  echo
  echo "==> $repo -> $dir"
  "$PYTHON" - "$repo" "$dir" "$ignore" <<'PY'
import sys

from huggingface_hub import snapshot_download

repo_id, local_dir, ignore = sys.argv[1:4]
patterns = [item for item in ignore.split(",") if item]
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    max_workers=8,
    ignore_patterns=patterns or None,
)
PY
}

if [ "$TARGET" = "all" ] || [ "$TARGET" = "jev27" ]; then
  download "autotrust/JEV-27B" "${JEV27_MODEL_DIR:-$ROOT/models/JEV-27B}" \
    "*.jpg,assets/*,reports/*"
fi

if [ "$TARGET" = "all" ] || [ "$TARGET" = "knowline" ]; then
  download "PelaAI/KnowLine-26B-A4B-Gen2.5" \
    "${KNOWLINE_26B_MODEL_DIR:-$ROOT/models/KnowLine-26B-A4B-Gen2.5}" \
    "README.md,README.zh.md,INFERENCE.md,SHA256SUMS"
fi

if [ "$TARGET" = "all" ] || [ "$TARGET" = "openjev" ]; then
  download "openjev/OpenJev-1.1" \
    "${OPENJEV_11_MODEL_DIR:-$ROOT/models/OpenJev-1.1}" \
    "README.md,assets/*"
fi

if [ "$TARGET" = "all" ] || [ "$TARGET" = "glide" ]; then
  download "fastino/GLiDE-27B" \
    "${GLIDE_27B_MODEL_DIR:-$ROOT/models/GLiDE-27B}" \
    "README.md,assets/*,*.webp,*.svg"
fi

check() {
  if [ ! -f "$1" ]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

if [ "$TARGET" = "all" ] || [ "$TARGET" = "jev27" ]; then
  DIR="${JEV27_MODEL_DIR:-$ROOT/models/JEV-27B}"
  check "$DIR/serve_decide.py"
  check "$DIR/calibration.json"
  check "$DIR/adapter_vllm/decision_head.json"
fi

if [ "$TARGET" = "all" ] || [ "$TARGET" = "knowline" ]; then
  DIR="${KNOWLINE_26B_MODEL_DIR:-$ROOT/models/KnowLine-26B-A4B-Gen2.5}"
  check "$DIR/knowline_server.py"
  check "$DIR/knowline_layout.py"
fi

if [ "$TARGET" = "all" ] || [ "$TARGET" = "openjev" ]; then
  DIR="${OPENJEV_11_MODEL_DIR:-$ROOT/models/OpenJev-1.1}"
  check "$DIR/config.json"
  check "$DIR/helper/compat.py"
  check "$DIR/helper/shim.py"
fi

if [ "$TARGET" = "all" ] || [ "$TARGET" = "glide" ]; then
  DIR="${GLIDE_27B_MODEL_DIR:-$ROOT/models/GLiDE-27B}"
  check "$DIR/glide/server.py"
  check "$DIR/readout.safetensors"
fi

echo
echo "All requested models are ready under $ROOT/models"
