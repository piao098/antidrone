#!/usr/bin/env bash
set -Eeuo pipefail

project=${1:-/root/shared-nvme/antidrone}
connections=${DOWNLOAD_CONNECTIONS:-128}
export PYTHONPATH="$project/env/py/lib/python3.12/site-packages:$project/src"
cd "$project"

base_url="https://hf-mirror.com/datasets/Yuan-Shenghai/MMAUD/resolve/main"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
status=0

download_one() {
  local sequence=$1 version=$2 kind=$3 bytes=$4 sha=$5
  local raw="$project/data/raw/mmaud/${version}_${sequence}"
  local filename remote_file remote_path
  remote_file="${sequence}.bag"
  if [[ "$kind" == "ground_truth" ]]; then
    remote_path="V2_V3/ground_truth/${remote_file}"
    filename="${sequence}_gt.bag"
  else
    remote_path="V2_V3/rosbag/${remote_file}"
    filename="$remote_file"
  fi
  mkdir -p "$raw"
  python3 "$project/src/parallel_range_download.py" \
    "$base_url/$remote_path" "$raw/$filename" "$sha" \
    --connections "$connections"
  test "$(stat -c%s "$raw/$filename")" = "$bytes"
  echo "verified sequence=$sequence kind=$kind bytes=$bytes sha256=$sha"
}

process_one() {
  local sequence=$1 version=$2
  local raw="$project/data/raw/mmaud/${version}_${sequence}"
  local data="$project/data/extracted/${version}_${sequence}"
  local reports="$project/reports/${version}_${sequence}"
  if [[ -e "$data" || -e "$reports" ]]; then
    echo "refusing to overwrite existing outputs for $sequence: $data $reports" >&2
    return 1
  fi
  local attempt
  for attempt in 1 2; do
    echo "process_start sequence=$sequence version=$version attempt=$attempt stamp=$stamp"
    if python3 "$project/src/process_v1_sequence.py" "$sequence" \
      "$raw/${sequence}.bag" "$raw/${sequence}_gt.bag" \
      --version "$version" --project "$project" --fast-extract \
      --image-codec jpg --image-quality 95 --resume-stamp "$stamp"; then
      echo "process_complete sequence=$sequence version=$version"
      return 0
    fi
    echo "process_attempt_failed sequence=$sequence attempt=$attempt" >&2
  done
  return 1
}

mkdir -p "$project/logs" "$project/.locks"
exec 9>"$project/.locks/m30s_download_process.lock"
echo "queue_waiting_for_existing_m30s_lock_utc=$(date -u +%FT%TZ)"
flock -x 9
echo "queue_lock_acquired_utc=$(date -u +%FT%TZ) connections=$connections"
echo "disk_before=$(df -B1 --output=avail "$project" | tail -1 | tr -d ' ')"

# These are held-out V2/V3 M300 sequences in experiment_spec.md.
download_one m300s1 v2 rosbag 14843146837 \
  ef08f32091c163c744ffc1f37f17baa710de79816927c9f0bd9346c1a4e3c0cc
download_one m300s1 v2 ground_truth 2120593 \
  1aad514bcd547cd9f1b88d66b3ceed3da8d4350e245c1ba8ee5dca47c0e9f9d5
download_one m300s2 v3 rosbag 21318200348 \
  90a3011b3ee8721728e866eb58aae29b538783827e8dd783d17efd116afbbd64
download_one m300s2 v3 ground_truth 4231766 \
  8455d55ede5c86ca347ba034a7e09b16049352c43405b84892e8ae4a79013757

process_one m300s1 v2 || status=1
process_one m300s2 v3 || status=1

echo "disk_after=$(df -B1 --output=avail "$project" | tail -1 | tr -d ' ')"
echo "queue_finished_utc=$(date -u +%FT%TZ) status=$status"
exit "$status"
