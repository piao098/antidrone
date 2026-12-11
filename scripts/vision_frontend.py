"""Run an open-vocabulary detector on MMAUD's paired fisheye images.

Only image frames referenced by the synchronized base report are processed.
The output is a sensor report: it does not use Leica ground truth and it does
not claim metric position without camera calibration.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from ultralytics import YOLOWorld


def referenced_images(path: Path) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            image = json.loads(line)["sensors"]["image"]
            name = image.get("image_path") if image.get("valid") else None
            if name and name not in seen:
                seen.add(name)
                result.append(name)
    return result


def evenly_spaced(items: list[str], count: int | None) -> list[str]:
    if count is None or count <= 0 or count >= len(items):
        return items
    indices = np.linspace(0, len(items) - 1, count, dtype=int)
    return [items[i] for i in indices]


def detection_dict(box, width: int, height: int, names: dict[int, str]) -> dict:
    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].detach().cpu().tolist())
    class_id = int(box.cls[0].detach().cpu())
    return {
        "class_id": class_id,
        "class_name": names.get(class_id, str(class_id)),
        "confidence": float(box.conf[0].detach().cpu()),
        "box_xyxy_pixels": [x1, y1, x2, y2],
        "center_pixels": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
        "size_pixels": [x2 - x1, y2 - y1],
        "center_normalized": [(x1 + x2) / (2.0 * width),
                              (y1 + y2) / (2.0 * height)],
        "size_normalized": [(x2 - x1) / width, (y2 - y1) / height],
    }


def draw(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    canvas = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det["box_xyxy_pixels"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f'{det["class_name"]} {det["confidence"]:.2f}'
        cv2.putText(canvas, label, (max(0, x1), max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                    cv2.LINE_AA)
    if not detections:
        cv2.putText(canvas, "no detection", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                    cv2.LINE_AA)
    return canvas


def run(args: argparse.Namespace) -> dict:
    all_names = referenced_images(Path(args.base_reports))
    image_names = evenly_spaced(all_names, args.sample_count)
    model = YOLOWorld(args.model)
    classes = [x.strip() for x in args.classes.split(",") if x.strip()]
    model.set_classes(classes)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    visual_dir = Path(args.visual_dir) if args.visual_dir else None
    if visual_dir:
        visual_dir.mkdir(parents=True, exist_ok=True)

    written = detections_total = frames_with_detections = 0
    with zipfile.ZipFile(args.archive) as archive, output.open("w", encoding="utf-8") as out:
        for start in range(0, len(image_names), args.batch_size):
            group = image_names[start:start + args.batch_size]
            sides: list[np.ndarray] = []
            metadata: list[tuple[str, str, np.ndarray]] = []
            for name in group:
                image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8),
                                     cv2.IMREAD_COLOR)
                if image is None or image.ndim != 3 or image.shape[1] % 2:
                    raise ValueError(f"invalid paired image: {name}")
                half = image.shape[1] // 2
                for side, view in (("left", image[:, :half]),
                                   ("right", image[:, half:])):
                    sides.append(view)
                    metadata.append((name, side, view))
            results = model.predict(
                sides, imgsz=args.image_size, conf=args.confidence,
                iou=args.iou, device=args.device, half=args.half,
                agnostic_nms=True, verbose=False,
            )
            per_image: dict[str, dict] = {}
            rendered: dict[str, dict[str, np.ndarray]] = {}
            for result, (name, side, view) in zip(results, metadata, strict=True):
                height, width = view.shape[:2]
                boxes = [] if result.boxes is None else [
                    detection_dict(box, width, height, result.names)
                    for box in result.boxes
                ]
                record = per_image.setdefault(name, {
                    "timestamp": float(PurePosixPath(name).stem),
                    "image_path": name,
                    "valid": True,
                    "coordinate_frame": "fisheye_pixels_uncalibrated",
                    "detector": {
                        "family": "YOLO-World",
                        "weights": Path(args.model).name,
                        "classes": classes,
                        "confidence_threshold": args.confidence,
                        "iou_threshold": args.iou,
                        "image_size": args.image_size,
                    },
                    "views": {},
                })
                record["views"][side] = {
                    "width": width, "height": height, "detections": boxes,
                }
                detections_total += len(boxes)
                if visual_dir:
                    rendered.setdefault(name, {})[side] = draw(view, boxes)
            for name in group:
                record = per_image[name]
                count = sum(len(v["detections"]) for v in record["views"].values())
                frames_with_detections += int(count > 0)
                out.write(json.dumps(record, separators=(",", ":")) + "\n")
                if visual_dir and written < args.visual_limit:
                    pair = np.concatenate([rendered[name]["left"],
                                           rendered[name]["right"]], axis=1)
                    filename = f"{written:03d}_{PurePosixPath(name).stem}.jpg"
                    cv2.imwrite(str(visual_dir / filename), pair,
                                [cv2.IMWRITE_JPEG_QUALITY, 88])
                written += 1

    return {
        "input_reference_frames": len(all_names),
        "processed_frames": written,
        "frames_with_detections": frames_with_detections,
        "detections": detections_total,
        "output": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("base_reports")
    parser.add_argument("model")
    parser.add_argument("output")
    parser.add_argument("--classes", default="drone,quadcopter,unmanned aerial vehicle")
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--visual-dir")
    parser.add_argument("--visual-limit", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
