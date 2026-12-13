"""Run the server-side MMAUD V1 preprocessing pipeline for one sequence."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def call(command: list[str], log) -> None:
    print("+", " ".join(command), flush=True)
    log.write("+ " + " ".join(command) + "\n"); log.flush()
    started = time.perf_counter()
    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - started
    message = f"DONE elapsed_seconds={elapsed:.3f} command={command[1]}"
    print(message, flush=True)
    log.write(message + "\n"); log.flush()


def call_if_missing(outputs: list[Path], command: list[str], log) -> None:
    if all(path.exists() and path.stat().st_size > 0 for path in outputs):
        message = "SKIP existing outputs: " + ", ".join(map(str, outputs))
        print(message, flush=True)
        log.write(message + "\n"); log.flush()
        return
    call(command, log)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sequence")
    p.add_argument("sensor_bag", type=Path)
    p.add_argument("ground_truth_bag", type=Path)
    p.add_argument("--version", choices=("v1", "v2", "v3"), default="v1")
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--resume-stamp")
    p.add_argument("--fast-extract", action="store_true")
    p.add_argument("--image-codec", choices=("jpg", "npy"), default="jpg")
    p.add_argument("--image-quality", type=int, default=95)
    args = p.parse_args()
    project = args.project.resolve()
    key = args.sequence.lower()
    prefix = args.version
    final_data = project / "data" / "extracted" / f"{prefix}_{key}"
    final_reports = project / "reports" / f"{prefix}_{key}"
    if final_data.exists() or final_reports.exists():
        raise FileExistsError("final sequence data/reports already exist")
    stamp = (args.resume_stamp or
             datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    data_stage = project / "data" / "staging" / f"{prefix}_{key}_{stamp}"
    report_stage = project / "tmp" / f"{prefix}_{key}_{stamp}"
    data_stage.mkdir(parents=True, exist_ok=bool(args.resume_stamp))
    report_stage.mkdir(parents=True, exist_ok=bool(args.resume_stamp))
    log_path = project / "logs" / f"process_v1_{key}_{stamp}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    src = project / "src"
    model = project / "env" / "yolov8s-worldv2.pt"
    calibration = project / "calibration" / "mmaud"
    base = report_stage / "base.jsonl"
    bag_dir = data_stage / "bag" if args.fast_extract else report_stage / "bag"
    fusion = report_stage / "fusion.jsonl"
    audio = report_stage / "audio.jsonl"
    vision_raw = report_stage / "vision_raw.jsonl"
    vision = report_stage / "vision.jsonl"
    sensor_source = (data_stage / "sensor_cache.zip"
                     if args.fast_extract else data_stage)
    with log_path.open("a" if args.resume_stamp else "w", encoding="utf-8") as log:
        if args.fast_extract:
            call_if_missing([data_stage / "fast_extract.json"], [
                py, str(src / "fast_mmaud_extract.py"),
                str(args.sensor_bag), str(args.ground_truth_bag),
                str(data_stage), args.sequence, "--gt-version",
                "v1" if args.version == "v1" else "v23",
                "--image-codec", args.image_codec,
                "--image-quality", str(args.image_quality)], log)
        elif not base.exists():
            call([py, str(src / "extract_v1_bag.py"), str(args.sensor_bag),
                  str(data_stage), args.sequence], log)
            if args.version == "v1":
                call([py, str(src / "extract_v1_bag.py"),
                      str(args.ground_truth_bag), str(data_stage), args.sequence,
                      "--ground-truth"], log)
            else:
                call([py, str(src / "extract_gt.py"),
                      str(args.ground_truth_bag), str(data_stage), args.sequence,
                      "--version", "v23"], log)
        call_if_missing([base], [py, str(src / "mmaud_preprocess.py"),
              str(sensor_source), str(base),
              "--sequence", args.sequence], log)
        if not args.fast_extract:
            call_if_missing([bag_dir / "radar_reports.jsonl"],
                 [py, str(src / "mmaud_bag.py"), str(args.sensor_bag),
                  str(bag_dir)], log)
        call_if_missing([fusion], [py, str(src / "assemble_reports.py"), str(base),
              str(bag_dir / "radar_reports.jsonl"), str(bag_dir), str(fusion)], log)
        call_if_missing([audio], [py, str(src / "audio_features.py"), str(fusion), str(bag_dir),
              str(audio)], log)
        call_if_missing([vision_raw], [py, str(src / "vision_frontend.py"), str(sensor_source), str(base),
              str(model), str(vision_raw), "--half", "--visual-dir",
              str(report_stage / "vision_samples"), "--visual-limit", "24"], log)
        call_if_missing([vision], [py, str(src / "add_camera_bearings.py"), str(vision_raw),
              str(calibration / "left.yaml"), str(calibration / "right.yaml"),
              str(vision)], log)
        call_if_missing([report_stage / "model_input.jsonl"],
             [py, str(src / "build_model_input.py"), str(base),
              str(bag_dir / "radar_reports.jsonl"), str(audio), str(vision),
              str(report_stage / "model_input.jsonl"),
              str(report_stage / "model_input.schema.json"),
              str(report_stage / "model_input.manifest.json"),
              "--sequence", args.sequence, "--version", args.version], log)
        call_if_missing([report_stage / "qc.json"],
             [py, str(src / "qc_model_input.py"),
              str(report_stage / "model_input.jsonl"),
              str(report_stage / "qc.json")], log)
    final_data.parent.mkdir(parents=True, exist_ok=True)
    final_reports.parent.mkdir(parents=True, exist_ok=True)
    data_stage.rename(final_data)
    report_stage.rename(final_reports)
    result = {"sequence": args.sequence, "version": args.version,
              "data": str(final_data),
              "reports": str(final_reports), "log": str(log_path),
              "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    (final_reports / "pipeline.json").write_text(json.dumps(result, indent=2),
                                                   encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
