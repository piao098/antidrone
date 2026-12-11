"""Add official MMAUD per-camera bearing observations to vision reports."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from omni_camera import OmniCamera, bearing_angles_deg


def enrich_detection(detection: dict, camera: OmniCamera,
                     center_std_fraction: float) -> dict:
    result = dict(detection)
    center = detection["center_pixels"]
    bearing = camera.pixel_to_bearing(center)
    if bearing is None:
        result["bearing_valid"] = False
        result["bearing_invalid_reason"] = "outside_omni_model_domain"
        return result
    jacobian = camera.bearing_jacobian(center)
    width, height = detection["size_pixels"]
    pixel_std = np.array([
        max(1.0, center_std_fraction * float(width)),
        max(1.0, center_std_fraction * float(height)),
    ])
    result.update({
        "bearing_valid": True,
        "bearing_camera": bearing.tolist(),
        "bearing_angles_deg": bearing_angles_deg(bearing),
        "bearing_angle_convention": ["azimuth_right", "elevation_down"],
    })
    if jacobian is not None:
        covariance = jacobian @ np.diag(pixel_std ** 2) @ jacobian.T
        result.update({
            "bearing_jacobian_camera_per_pixel": jacobian.tolist(),
            "center_std_pixels_proxy": pixel_std.tolist(),
            "bearing_covariance_camera_proxy": covariance.tolist(),
            "angular_std_deg_proxy": math.degrees(
                math.sqrt(max(0.0, float(np.trace(covariance))))),
        })
    return result


def run(args: argparse.Namespace) -> dict:
    cameras = {
        "left": OmniCamera.from_kalibr_yaml(args.left_calibration),
        "right": OmniCamera.from_kalibr_yaml(args.right_calibration),
    }
    input_path, output_path = Path(args.input), Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = detections = valid_bearings = invalid_bearings = 0
    with input_path.open(encoding="utf-8") as source, \
            output_path.open("w", encoding="utf-8") as target:
        for line in source:
            record = json.loads(line)
            views = {}
            for side, view in record["views"].items():
                if side not in cameras:
                    raise ValueError(f"unexpected camera side: {side}")
                camera = cameras[side]
                if (view["width"], view["height"]) != (camera.width, camera.height):
                    raise ValueError(f"resolution mismatch for {side}")
                enriched = [enrich_detection(item, camera,
                                             args.center_std_fraction)
                            for item in view["detections"]]
                detections += len(enriched)
                valid_bearings += sum(bool(x["bearing_valid"]) for x in enriched)
                invalid_bearings += sum(not bool(x["bearing_valid"]) for x in enriched)
                views[side] = {**view, "camera_frame": f"{side}_camera_optical",
                               "calibration_sha256": camera.source_sha256,
                               "detections": enriched}
            output_record = {
                **record,
                "coordinate_frame": "paired_fisheye_pixels_and_per_camera_bearings",
                "bearing_model": {
                    "camera_model": "Kalibr_aslam_omni",
                    "distortion_model": "radtan",
                    "axis_convention": "+x right, +y down, +z optical forward",
                    "metric_depth_available": False,
                    "center_uncertainty": {
                        "status": "heuristic_proxy_not_calibrated",
                        "pixel_std_rule": "max(1 px, fraction * box_size)",
                        "fraction": args.center_std_fraction,
                    },
                    "paired_image_order": ["left", "right"],
                    "paired_image_order_status": args.mapping_status,
                },
                "views": views,
            }
            target.write(json.dumps(output_record, separators=(",", ":")) + "\n")
            rows += 1
    return {
        "rows": rows,
        "detections": detections,
        "valid_bearings": valid_bearings,
        "invalid_bearings": invalid_bearings,
        "output": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("left_calibration")
    parser.add_argument("right_calibration")
    parser.add_argument("output")
    parser.add_argument("--center-std-fraction", type=float, default=0.05)
    parser.add_argument("--mapping-status", default="working_assumption")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
