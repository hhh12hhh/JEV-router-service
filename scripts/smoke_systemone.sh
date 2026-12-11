#!/usr/bin/env bash
# Smoke-test the TypeSafe-compatible gateway.
# Usage: bash scripts/smoke_systemone.sh

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

PORT="${PORT:-}"
API_KEY="${SERVICE_API_KEY:-}"
DEFAULT_MODEL="${DEFAULT_JEV_MODEL:-}"
if [ -f .env ]; then
  [ -z "$PORT" ] && PORT="$(sed -n 's/^PORT=\(.*\)$/\1/p' .env | tail -1)"
  [ -z "$API_KEY" ] && API_KEY="$(sed -n 's/^SERVICE_API_KEY=\(.*\)$/\1/p' .env | tail -1)"
  [ -z "$DEFAULT_MODEL" ] && DEFAULT_MODEL="$(sed -n 's/^DEFAULT_JEV_MODEL=\(.*\)$/\1/p' .env | tail -1)"
fi
PORT="${PORT:-8100}"
DEFAULT_MODEL="${DEFAULT_MODEL:-autotrust/JEV-27B}"
BASE="http://127.0.0.1:${PORT}"
WAIT_SECS="${WAIT_SECS:-2400}"

AUTH=()
if [ -n "$API_KEY" ]; then
  AUTH=(-H "Authorization: Bearer ${API_KEY}")
fi

echo "Waiting for ${BASE}/health/ready ..."
waited=0
while [ "$waited" -lt "$WAIT_SECS" ]; do
  if curl -sf -m 5 "${BASE}/health/ready" >/dev/null 2>&1; then
    echo "Gateway is ready after ${waited}s"
    break
  fi
  sleep 5
  waited=$((waited + 5))
done

if ! curl -sf -m 5 "${BASE}/health/ready" >/dev/null 2>&1; then
  echo "Gateway did not become ready within ${WAIT_SECS}s" >&2
  exit 1
fi

echo
echo "== GET /v1/models"
curl -sS "${BASE}/v1/models" "${AUTH[@]}"

echo
echo "== POST /v1/systemone"
BODY="$(mktemp)"
trap 'rm -f "$BODY"' EXIT
cat > "$BODY" <<JSON
{
  "model": "${DEFAULT_MODEL}",
  "state": "Order #4821 was delivered to the wrong address and the customer wants it re-sent today.",
  "questions": {
    "action": {
      "type": "choice",
      "instructions": "What should support do next?",
      "criteria": {
        "resend": "Re-ship the order",
        "refund": "Refund the order",
        "investigate": "Open a carrier investigation"
      }
    },
    "urgent": {
      "type": "noul",
      "instructions": "Is the request time-sensitive?"
    },
    "priority": {
      "type": "score",
      "instructions": "How urgent is this?",
      "criteria": ["None", "Low", "Medium", "High", "Urgent", "Critical"]
    }
  }
}
JSON
curl -sS -X POST "${BASE}/v1/systemone" \
  -H "Content-Type: application/json" "${AUTH[@]}" \
  --data-binary "@${BODY}"
echo
