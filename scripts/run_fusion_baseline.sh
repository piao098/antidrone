#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 RUN_ROOT" >&2
  exit 2
fi

run_root=$1
if [[ -e "$run_root" ]]; then
  echo "run root already exists: $run_root" >&2
  exit 3
fi

project_root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$run_root"
exec > >(tee -a "$run_root/run.log") 2>&1

echo "started_utc=$(date -u +%FT%TZ)"
echo "project_root=$project_root"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader

python "$project_root/scripts/train_fusion_mlp.py" \
  --data "mavic3=$project_root/reports/model_input.jsonl" \
  --data "avata=$project_root/reports/v1_avata/model_input.jsonl" \
  --data "m300=$project_root/reports/v1_m300/model_input.jsonl" \
  --data "pham4=$project_root/reports/v1_pham4/model_input.jsonl" \
  --data "m30s1=$project_root/reports/v2_m30s1/model_input.jsonl" \
  --output "$run_root/model" \
  --epochs 400 \
  --patience 40 \
  --batch-size 256 \
  --seed 42 \
  --sampling sequence_balanced

python "$project_root/scripts/eval_fusion_mlp.py" \
  "$run_root/model" \
  --data "mavic2=$project_root/reports/v1_mavic2/model_input.jsonl" \
  --data "m30s2=$project_root/reports/v3_m30s2/model_input.jsonl" \
  --output "$run_root/test"

echo "finished_utc=$(date -u +%FT%TZ)"
