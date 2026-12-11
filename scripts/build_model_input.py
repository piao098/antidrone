"""Build compact, leakage-safe MMAUD reports for the final fusion model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from bisect import bisect_left
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nearest(records: list[dict], times: list[float], target: float,
            tolerance: float) -> dict | None:
    if not records:
        return None
    index = bisect_left(times, target)
    candidates = records[max(0, index - 1):min(len(records), index + 1)]
    hit = min(candidates, key=lambda x: abs(x["timestamp"] - target))
    return hit if abs(hit["timestamp"] - target) <= tolerance else None


def dbscan_labels(xyz: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    if len(xyz) == 0:
        return np.empty(0, dtype=np.int32)
    tree = cKDTree(xyz)
    labels = np.full(len(xyz), -2, dtype=np.int32)
    cluster_id = 0
    for seed in range(len(xyz)):
        if labels[seed] != -2:
            continue
        neighbors = tree.query_ball_point(xyz[seed], eps)
        if len(neighbors) < min_samples:
            labels[seed] = -1
            continue
        labels[seed] = cluster_id
        queue = deque(neighbors)
        queued = set(neighbors)
        while queue:
            idx = queue.popleft()
            if labels[idx] == -1:
                labels[idx] = cluster_id
            if labels[idx] != -2:
                continue
            labels[idx] = cluster_id
            local = tree.query_ball_point(xyz[idx], eps)
            if len(local) >= min_samples:
                for neighbor in local:
                    if neighbor not in queued:
                        queued.add(neighbor)
                        queue.append(neighbor)
        cluster_id += 1
    return labels


def compact_lidar(entry: dict, top_k: int) -> dict:
    clusters = []
    for rank, cluster in enumerate(entry.get("clusters", [])[:top_k]):
        clusters.append({
            "candidate_rank_by_point_count": rank,
            "position_sensor": cluster["position_sensor"],
            "extent": cluster["extent"],
            "point_count": cluster["point_count"],
            "covariance_sensor": cluster["covariance_sensor"],
            "range": cluster["range"],
        })
    return {
        "valid": bool(entry.get("valid")),
        "timestamp": entry.get("timestamp"),
        "age_seconds": entry.get("age_seconds"),
        "point_count": entry.get("point_count", 0),
        "missing_reason": entry.get("missing_reason"),
        "coordinate_frame": "sensor_local_unregistered",
        "candidate_order": "point_count_descending_not_truth_selected",
        "candidates": clusters,
    }


def stats(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return {"mean": None, "std": None, "min": None, "max": None}
    return {"mean": float(finite.mean()), "std": float(finite.std()),
            "min": float(finite.min()), "max": float(finite.max())}


def radar_clusters(entry: dict | None, eps: float, min_samples: int,
                   top_k: int) -> dict:
    if entry is None or not entry.get("points"):
        return {"valid": False, "candidates": []}
    points = entry["points"]
    xyz = np.asarray([p["position_sensor"] for p in points], dtype=np.float64)
    good = np.isfinite(xyz).all(axis=1)
    xyz = xyz[good]
    points = [p for p, keep in zip(points, good, strict=True) if keep]
    labels = dbscan_labels(xyz, eps, min_samples)
    candidates = []
    for label in np.unique(labels):
        if label < 0:
            continue
        indices = np.flatnonzero(labels == label)
        cloud = xyz[indices]
        covariance = np.cov(cloud.T) if len(cloud) > 1 else np.zeros((3, 3))
        item = {
            "position_sensor": cloud.mean(axis=0).tolist(),
            "extent": (cloud.max(axis=0) - cloud.min(axis=0)).tolist(),
            "point_count": int(len(cloud)),
            "covariance_sensor": np.atleast_2d(covariance).tolist(),
            "range_from_position": float(np.linalg.norm(cloud.mean(axis=0))),
            "features": {},
        }
        for field in ("Doppler", "Range", "Power", "Alpha", "Beta"):
            values = np.asarray([points[i].get(field, math.nan) for i in indices])
            item["features"][field] = stats(values)
        candidates.append(item)
    candidates.sort(key=lambda x: x["point_count"], reverse=True)
    return {
        "valid": bool(candidates), "timestamp": entry.get("timestamp"),
        "coordinate_frame": entry.get("frame_id", "sensor_local"),
        "candidate_order": "point_count_descending_not_truth_selected",
        "raw_point_count": len(points), "candidates": candidates[:top_k],
    }


def radar_tracks(entry: dict | None, top_k: int) -> dict:
    if entry is None:
        return {"valid": False, "candidates": []}
    candidates = [{
        "position_sensor": p.get("position_sensor"),
        "reported_velocity_fields": [p.get("VeloX"), p.get("VeloY"), p.get("VeloZ")],
        "reported_class": p.get("Class"),
        "reported_confidence": p.get("Confidence"),
    } for p in entry.get("points", [])[:top_k]]
    return {
        "valid": bool(candidates), "timestamp": entry.get("timestamp"),
        "coordinate_frame": entry.get("frame_id", "sensor_local"),
        "field_warning": "Velo fields preserved as reported; semantics not independently verified",
        "candidates": candidates,
    }


def schema() -> dict:
    vector3 = {"type": "array", "minItems": 3, "maxItems": 3,
               "items": {"type": "number"}}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "MMAUD compact single-time fusion record",
        "type": "object",
        "required": ["timestamp", "split", "inputs", "target"],
        "properties": {
            "timestamp": {"type": "number"},
            "split": {"enum": ["train", "gap", "validation"]},
            "inputs": {"type": "object", "required": [
                "vision", "lidar_360", "livox_avia", "radar_tracks",
                "radar_points", "audio"]},
            "target": {"type": "object", "required": ["position_world"],
                       "properties": {"position_world": vector3}},
        },
    }


def validate(records: list[dict]) -> dict:
    if not records:
        raise ValueError("no records")
    timestamps = [x["timestamp"] for x in records]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("timestamps are not strictly increasing")
    counts = defaultdict(int)
    for record in records:
        counts[record["split"]] += 1
        if "ground_truth" in record["inputs"]:
            raise ValueError("target leakage: ground_truth is inside inputs")
        if len(record["target"]["position_world"]) != 3:
            raise ValueError("invalid target position")
        if set(record["inputs"]["audio"]["channels"]) != {
                "audio1", "audio2", "audio3", "audio4"}:
            raise ValueError("audio channels incomplete")
    if counts["validation"] / len(records) < 0.30:
        raise ValueError("validation split is below 30 percent")
    order = {"train": 0, "gap": 1, "validation": 2}
    if any(order[b["split"]] < order[a["split"]]
           for a, b in zip(records, records[1:])):
        raise ValueError("split order is not contiguous")
    return {"rows": len(records), "split_counts": dict(counts),
            "validation_fraction": counts["validation"] / len(records)}


def run(args: argparse.Namespace) -> dict:
    base_path, radar_path = Path(args.base_reports), Path(args.radar_reports)
    audio_path, vision_path = Path(args.audio_features), Path(args.vision_reports)
    base = load_jsonl(base_path)
    audio = {x["timestamp"]: x for x in load_jsonl(audio_path)}
    vision_records = load_jsonl(vision_path)
    vision = {x["image_path"]: x for x in vision_records}
    vision_has_bearings = any(
        record.get("bearing_model") is not None
        for record in vision_records[:10]
    )
    vision_calibration = {}
    vision_mapping_status = None
    if vision_has_bearings and vision_records:
        vision_calibration = {
            side: view.get("calibration_sha256")
            for side, view in vision_records[0].get("views", {}).items()
            if view.get("calibration_sha256")
        }
        vision_mapping_status = vision_records[0].get(
            "bearing_model", {}).get("paired_image_order_status")
    by_topic: dict[str, list[dict]] = defaultdict(list)
    for record in load_jsonl(radar_path):
        by_topic[record["topic"]].append(record)
    radar_index = {}
    for topic, values in by_topic.items():
        values.sort(key=lambda x: x["timestamp"])
        radar_index[topic] = (values, [x["timestamp"] for x in values])

    start, end = base[0]["timestamp"], base[-1]["timestamp"]
    validation_start = start + args.train_fraction * (end - start)
    gap_start = validation_start - args.gap_seconds
    records = []
    for item in base:
        timestamp = item["timestamp"]
        split = ("validation" if timestamp >= validation_start else
                 "gap" if timestamp >= gap_start else "train")
        image_ref = item["sensors"]["image"].get("image_path")
        vision_item = vision.get(image_ref, {"valid": False,
            "image_path": image_ref, "missing_reason": "vision_frontend_missing"})
        track_values, track_times = radar_index.get("/radar_trk", ([], []))
        point_values, point_times = radar_index.get("/radar_enhanced_pcl", ([], []))
        track = nearest(track_values, track_times, timestamp, args.tolerance)
        points = nearest(point_values, point_times, timestamp, args.tolerance)
        audio_item = audio.get(timestamp)
        if audio_item is None:
            raise ValueError(f"missing audio features at {timestamp}")
        records.append({
            "timestamp": timestamp, "split": split,
            "inputs": {
                "vision": vision_item,
                "lidar_360": compact_lidar(item["sensors"]["lidar_360"],
                                           args.lidar_top_k),
                "livox_avia": compact_lidar(item["sensors"]["livox_avia"],
                                            args.lidar_top_k),
                "radar_tracks": radar_tracks(track, args.radar_top_k),
                "radar_points": radar_clusters(points, args.radar_eps,
                                                args.radar_min_samples,
                                                args.radar_top_k),
                "audio": audio_item,
            },
            "target": {"position_world": item["ground_truth"],
                       "source": "Leica_ground_truth",
                       "use": "supervision_and_evaluation_only"},
        })

    validation = validate(records)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    schema_path = Path(args.schema)
    schema_path.write_text(json.dumps(schema(), indent=2), encoding="utf-8")
    manifest = {
        "dataset": "MMAUD V1 Mavic3",
        "representation": "single_time_compact_sensor_reports",
        "rows": len(records),
        "split": {**validation, "method": "continuous_time",
                  "validation_start_timestamp": validation_start,
                  "gap_start_timestamp": gap_start,
                  "gap_seconds": args.gap_seconds},
        "coordinate_limitations": [
            "Leica target is world position",
            "LiDAR and Livox candidates remain in unregistered sensor frames",
            "radar candidates remain in the bag frame",
            ("vision includes per-camera unit bearings from official omni+radtan "
             "intrinsics, but has no metric depth or cross-sensor extrinsics"
             if vision_has_bearings else
             "vision detections remain in uncalibrated fisheye pixels")],
        "vision_representation": (
            "pixels_plus_official_intrinsics_bearing"
            if vision_has_bearings else "uncalibrated_fisheye_pixels"),
        "vision_calibration_sha256": vision_calibration,
        "vision_mapping_status": vision_mapping_status,
        "source_sha256": {str(p): sha256(p) for p in
                          (base_path, radar_path, audio_path, vision_path)},
        "output": {"path": str(output), "sha256": sha256(output),
                   "bytes": output.stat().st_size},
        "schema": str(schema_path),
        "parameters": {"tolerance_seconds": args.tolerance,
                       "lidar_top_k": args.lidar_top_k,
                       "radar_top_k": args.radar_top_k,
                       "radar_eps": args.radar_eps,
                       "radar_min_samples": args.radar_min_samples},
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_reports")
    parser.add_argument("radar_reports")
    parser.add_argument("audio_features")
    parser.add_argument("vision_reports")
    parser.add_argument("output")
    parser.add_argument("schema")
    parser.add_argument("manifest")
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--gap-seconds", type=float, default=2.0)
    parser.add_argument("--lidar-top-k", type=int, default=32)
    parser.add_argument("--radar-top-k", type=int, default=16)
    parser.add_argument("--radar-eps", type=float, default=0.8)
    parser.add_argument("--radar-min-samples", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
