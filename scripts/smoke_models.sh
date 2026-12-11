#!/usr/bin/env bash
# Check each local model server directly (bypassing the gateway).
# Usage: bash scripts/smoke_models.sh

set -uo pipefail

check() {
  local name="$1" url="$2" health_path="${3:-/health}" model="${4:-m}"
  echo
  echo "== ${name}: ${url}${health_path}"
  if ! curl -sf -m 10 "${url}${health_path}"; then
    echo "${name} is not healthy" >&2
    return 1
  fi
  echo
  echo "== ${name}: POST /v1/systemone"
  curl -sS -m 120 -X POST "${url}/v1/systemone" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${model}\",\"state\":\"I was charged twice for invoice 4411.\",\"questions\":{\"billing\":{\"type\":\"noul\",\"instructions\":\"Is this about billing?\"}}}"
  echo
}

status=0
check "KnowLine-26B" "http://127.0.0.1:${KNOWLINE_26B_PORT:-8080}" || status=1
check "OpenJev-1.1" "http://127.0.0.1:${OPENJEV_11_PORT:-8081}" "/v1/version" "openjev-1.1" || status=1
check "GLiDE-27B" "http://127.0.0.1:${GLIDE_27B_PORT:-8082}" || status=1
exit "$status"
