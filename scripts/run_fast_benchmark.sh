#!/usr/bin/env bash
set -euo pipefail

project=${1:-/root/shared-nvme/antidrone}
main_pid=${2:?pass the V1 queue PID}
holdout_pid=${3:?pass the holdout queue PID}
sensor_bag=${4:-$project/data/raw/mmaud/v1_avata/Avata.bag}
truth_bag=${5:-$project/data/raw/mmaud/v1_avata/Avata_gt.bag}
sequence=${6:-AvataBench}
export PYTHONPATH="$project/env/py/lib/python3.12/site-packages:$project/src"
cd "$project"

while kill -0 "$main_pid" 2>/dev/null || kill -0 "$holdout_pid" 2>/dev/null; do
  sleep 60
done

stamp=$(date -u +%Y%m%dT%H%M%SZ)
log="$project/logs/fast_benchmark_${stamp}.log"
{
  echo "benchmark_started_utc=$(date -u +%FT%TZ)"
  echo "sensor_bag=$sensor_bag"
  echo "truth_bag=$truth_bag"
  echo "sensor_bytes=$(stat -c%s "$sensor_bag")"
  echo "truth_bytes=$(stat -c%s "$truth_bag")"
  echo "disk_before=$(df -B1 --output=avail "$project" | tail -1 | tr -d ' ')"
  benchmark_start=$(date +%s.%N)
  nice -n 15 ionice -c 3 python3 src/process_v1_sequence.py \
    "$sequence" "$sensor_bag" "$truth_bag" --version v1 \
    --project "$project" --fast-extract --image-codec jpg --image-quality 95
  benchmark_end=$(date +%s.%N)
  echo "total_wall_seconds=$(python3 -c "print(float('$benchmark_end')-float('$benchmark_start'))")"
  echo "disk_after=$(df -B1 --output=avail "$project" | tail -1 | tr -d ' ')"
  du -sb "$project/data/extracted/v1_${sequence,,}" \
    "$project/reports/v1_${sequence,,}" 2>/dev/null || true
  echo "benchmark_finished_utc=$(date -u +%FT%TZ)"
} > "$log" 2>&1

echo "FAST_BENCHMARK_COMPLETE log=$log"
