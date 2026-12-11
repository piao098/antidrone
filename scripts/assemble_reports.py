"""Assemble one heterogeneous sensor-report record per ground-truth time."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def nearest(records: list[dict], times: list[float], target: float, tolerance: float):
    if not records:
        return None
    i = bisect_left(times, target)
    candidates = records[max(0, i - 1):min(len(records), i + 1)]
    hit = min(candidates, key=lambda x: abs(x["timestamp"] - target))
    return hit if abs(hit["timestamp"] - target) <= tolerance else None


def run(base_reports: str, radar_reports: str, audio_dir: str, output: str,
        tolerance: float = 0.1) -> dict:
    base = load_jsonl(Path(base_reports))
    radar = load_jsonl(Path(radar_reports))
    radar_by_topic = {}
    for topic in ("/radar_pcl", "/radar_trk", "/radar_enhanced_pcl"):
        values = sorted((x for x in radar if x["topic"] == topic),
                        key=lambda x: x["timestamp"])
        radar_by_topic[topic] = (values, [x["timestamp"] for x in values])
    audio = {}
    for channel in range(1, 5):
        path = Path(audio_dir) / f"audio{channel}.jsonl"
        values = load_jsonl(path)
        audio[f"audio{channel}"] = (values, [x["timestamp"] for x in values])
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"base": 0, **{k: 0 for k in radar_by_topic},
              **{k: 0 for k in audio}}
    with out_path.open("w", encoding="utf-8") as handle:
        for record in base:
            t = record["timestamp"]
            merged = {"timestamp": t, "ground_truth": record["ground_truth"],
                      "sensors": dict(record["sensors"]), "rosbag": {}}
            counts["base"] += 1
            for topic, (values, times) in radar_by_topic.items():
                hit = nearest(values, times, t, tolerance)
                key = topic.rsplit("/", 1)[-1]
                merged["rosbag"][key] = hit or {"valid": False}
                counts[topic] += int(hit is not None)
            for key, (values, times) in audio.items():
                hit = nearest(values, times, t, tolerance)
                merged["rosbag"][key] = {
                    "valid": hit is not None,
                    "timestamp": hit["timestamp"] if hit else None,
                    "age_seconds": hit["timestamp"] - t if hit else None,
                    "file": f"{key}.mp3",
                    "offset": hit["offset"] if hit else None,
                    "length": hit["length"] if hit else None,
                }
                counts[key] += int(hit is not None)
            handle.write(json.dumps(merged, separators=(",", ":")) + "\n")
    return {"rows": len(base), "matched": counts, "output": str(out_path),
            "tolerance_seconds": tolerance}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_reports")
    parser.add_argument("radar_reports")
    parser.add_argument("audio_dir")
    parser.add_argument("output")
    parser.add_argument("--tolerance", type=float, default=0.1)
    args = parser.parse_args()
    print(json.dumps(run(args.base_reports, args.radar_reports, args.audio_dir,
                         args.output, args.tolerance), indent=2))


if __name__ == "__main__":
    main()
