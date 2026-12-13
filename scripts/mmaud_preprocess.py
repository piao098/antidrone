"""Build single-time MMAUD sensor reports from the extracted V1 archive.

The script deliberately does not use ground truth to choose detections. It
creates raw/sensor reports for downstream fusion; positions are only emitted
for point-cloud clusters in the sensor coordinate frame.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import io
import json
import math
import zipfile
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import cv2
from scipy.spatial import cKDTree

SENSORS = ("image", "lidar_360", "livox_avia", "radar_enhance_pcl")


def timestamp_from_name(name: str) -> float:
    return float(PurePosixPath(name).stem)


@contextmanager
def open_source(source: str):
    path = Path(source)
    if path.is_dir():
        yield path
    else:
        with zipfile.ZipFile(path) as archive:
            yield archive


def source_names(source: Path | zipfile.ZipFile) -> list[str]:
    if isinstance(source, zipfile.ZipFile):
        return source.namelist()
    return [p.relative_to(source).as_posix() for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in {".npy", ".png", ".jpg", ".jpeg"}]


def load_array(source: Path | zipfile.ZipFile, name: str) -> np.ndarray:
    suffix = PurePosixPath(name).suffix.lower()
    if isinstance(source, zipfile.ZipFile):
        payload = source.read(name)
        if suffix in {".jpg", ".jpeg", ".png"}:
            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"could not decode image {name}")
            return image
        return np.load(io.BytesIO(payload), allow_pickle=False)
    path = source.joinpath(*PurePosixPath(name).parts)
    if suffix in {".jpg", ".jpeg", ".png"}:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"could not decode image {name}")
        return image
    return np.load(path, allow_pickle=False)


def clusters(points: np.ndarray, eps: float, min_samples: int) -> list[dict]:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        return []
    xyz = points[:, :3]
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    xyz = xyz[np.linalg.norm(xyz, axis=1) > 1e-6]
    if len(xyz) == 0:
        return []
    if len(xyz) > 12000:
        xyz = xyz[:: math.ceil(len(xyz) / 12000)]
    # KD-tree DBSCAN avoids installing packages into the managed base image.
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
        frontier = list(neighbors)
        queued = set(frontier)
        cursor = 0
        while cursor < len(frontier):
            point_idx = frontier[cursor]
            cursor += 1
            if labels[point_idx] == -1:
                labels[point_idx] = cluster_id
            if labels[point_idx] != -2:
                continue
            labels[point_idx] = cluster_id
            local = tree.query_ball_point(xyz[point_idx], eps)
            if len(local) >= min_samples:
                for neighbor in local:
                    if neighbor not in queued:
                        queued.add(neighbor)
                        frontier.append(neighbor)
        cluster_id += 1
    result = []
    for label in np.unique(labels):
        if label < 0:
            continue
        cloud = xyz[labels == label]
        center = cloud.mean(axis=0)
        extent = cloud.max(axis=0) - cloud.min(axis=0)
        cov = np.cov(cloud.T) if len(cloud) > 1 else np.zeros((3, 3))
        result.append({
            "position_sensor": center.tolist(),
            "extent": extent.tolist(),
            "point_count": int(len(cloud)),
            "covariance_sensor": np.atleast_2d(cov).tolist(),
            "range": float(np.linalg.norm(center)),
        })
    return sorted(result, key=lambda c: c["point_count"], reverse=True)


def nearest(items: list[tuple[float, str]], times: list[float], target: float,
            tolerance: float) -> tuple[float, str] | None:
    i = bisect_left(times, target)
    candidates = items[max(0, i - 1):min(len(items), i + 1)]
    if not candidates:
        return None
    hit = min(candidates, key=lambda x: abs(x[0] - target))
    return hit if abs(hit[0] - target) <= tolerance else None


def run(archive: str, output: str, tolerance: float = 0.1,
        lidar_eps: float = 0.35, radar_eps: float = 0.8,
        min_samples: int = 4, sequence: str | None = None) -> dict:
    with open_source(archive) as zf:
        groups: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for name in source_names(zf):
            p = PurePosixPath(name)
            if len(p.parts) != 3 or p.suffix.lower() not in (
                    ".npy", ".png", ".jpg", ".jpeg"):
                continue
            if sequence is not None and p.parts[0] != sequence:
                continue
            sensor = p.parts[1]
            if sensor == "ground_truth" or sensor in SENSORS:
                groups[sensor].append((timestamp_from_name(name), name))
        for values in groups.values():
            values.sort()
        gt = groups.get("ground_truth", [])
        if not gt:
            raise ValueError("archive has no ground_truth timestamps")
        indices = {sensor: [x[0] for x in groups.get(sensor, [])] for sensor in SENSORS}
        counts = defaultdict(int)
        with open(output, "w", encoding="utf-8") as out:
            for t, gt_name in gt:
                truth = load_array(zf, gt_name).astype(float).reshape(-1)[:3]
                report = {"timestamp": t, "ground_truth": truth.tolist(), "sensors": {}}
                for sensor in SENSORS:
                    # Keep each record aligned to the nearest measurement time
                    # without consuming it. Multiple ground-truth ticks can
                    # legitimately share one slower sensor report.
                    hit = nearest(groups.get(sensor, []), indices[sensor], t, tolerance)
                    entry = {"valid": hit is not None}
                    if hit is None:
                        report["sensors"][sensor] = entry
                        continue
                    ts, name = hit
                    entry.update({"timestamp": ts, "age_seconds": ts - t})
                    if sensor == "image":
                        entry.update({"image_path": name,
                                      "detector": "not_run_no_verified_bbox_weights"})
                    else:
                        arr = load_array(zf, name)
                        points = arr.reshape(-1, arr.shape[-1]) if arr.ndim > 1 else np.empty((0, 3))
                        if points.shape[1] < 3:
                            report["sensors"][sensor] = {
                                "valid": False, "missing_reason": "invalid_point_shape"}
                            continue
                        nonzero = points[np.isfinite(points[:, :3]).all(axis=1) &
                                         (np.linalg.norm(points[:, :3], axis=1) > 1e-6)]
                        is_radar = sensor == "radar_enhance_pcl"
                        entry["point_count"] = int(len(nonzero))
                        entry["clusters"] = clusters(
                            nonzero, radar_eps if is_radar else lidar_eps, min_samples)
                        entry["valid"] = bool(len(nonzero))
                        if sensor == "livox_avia" and len(nonzero) == 0:
                            entry["missing_reason"] = "empty_scan"
                    report["sensors"][sensor] = entry
                    counts[sensor] += int(entry["valid"])
                out.write(json.dumps(report, separators=(",", ":")) + "\n")
    return {"sequence": sequence, "ground_truth_frames": len(gt),
            "valid_reports": dict(counts),
            "tolerance_seconds": tolerance, "output": output}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", help="Path to extracted MMAUD V1 zip")
    ap.add_argument("output", help="Output JSONL report path")
    ap.add_argument("--tolerance", type=float, default=0.1)
    ap.add_argument("--lidar-eps", type=float, default=0.35)
    ap.add_argument("--radar-eps", type=float, default=0.8)
    ap.add_argument("--min-samples", type=int, default=4)
    ap.add_argument("--sequence")
    args = ap.parse_args()
    print(json.dumps(run(args.archive, args.output, args.tolerance,
                         args.lidar_eps, args.radar_eps, args.min_samples,
                         args.sequence), indent=2))


if __name__ == "__main__":
    main()
