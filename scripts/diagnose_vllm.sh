#!/usr/bin/env bash
# Collect the information needed to explain "container jev27-vllm is unhealthy".
# Usage: bash scripts/diagnose_vllm.sh

set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "== docker compose ps =="
docker compose ps -a || true

echo
echo "== resolved config (no secrets) =="
docker compose config 2>/dev/null \
  | grep -E 'image:|VLLM_|CUDA_VISIBLE_DEVICES|JEV27_MODEL_DIR|start_period|retries' || true

echo
echo "== container state =="
docker inspect -f 'status={{.State.Status}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}}' jev27-vllm 2>/dev/null || true
docker inspect -f '{{json .State.Health}}' jev27-vllm 2>/dev/null || true

echo
echo "== mounts =="
docker inspect -f '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}' jev27-vllm 2>/dev/null || true

echo
echo "== model files =="
du -sh models/JEV-27B 2>/dev/null || true
ls -lh models/JEV-27B 2>/dev/null | head -30 || true
ls -lh models/JEV-27B/adapter_vllm 2>/dev/null || true

echo
echo "== gpu =="
nvidia-smi -L 2>/dev/null || true

echo
echo "== vllm logs (last 300 lines) =="
docker compose logs --tail=300 jev27-vllm 2>&1 || true
