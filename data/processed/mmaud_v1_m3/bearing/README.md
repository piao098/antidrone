# MMAUD V1 Mavic3 bearing-enhanced reports

Generated on 2026-12-12 without overwriting the original uncalibrated reports.

- `vision.jsonl`: 833 visual records. The original YOLO pixel fields are preserved; 485 detections additionally contain per-camera unit bearings from the official `omni+radtan` intrinsics.
- `model_input.jsonl`: 833 compact multimodal fusion records; 571 train, 10 temporal gap, 252 validation.
- `schema.json` and `manifest.json`: validation schema, source hashes, split and output hash.
- `rectified_sample.jpg`: top row is the scaled original paired fisheye frame; bottom row is a 90-degree perspective diagnostic view for the left and right calibrations.

Important limitation: the paired image order is still marked `working_assumption`. The sequence bag has no `CameraInfo`, TF, or verified stereo/cross-sensor extrinsics, so the bearings are not metric 3D positions and must not be mixed directly with Leica/LiDAR/radar coordinates.
