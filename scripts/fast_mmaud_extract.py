"""Single-pass, nearest-to-ground-truth MMAUD sensor extraction.

The legacy pipeline writes every image and point cloud to individual files and
then reads the same ROS bag again for radar and audio.  This extractor reads
the sensor bag once, keeps only reports needed by the Leica timestamps, and
writes one ZIP cache plus compact radar/audio reports.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore


GRID = np.array([1.135169, 8.351854, 0.555976], dtype=np.float64)
V23_ROTATION = np.array([
    [0.90377613, 0.42799825, 0.00250999],
    [-0.42800321, 0.90377516, 0.00195096],
    [-0.00143346, -0.00283751, 0.99999495],
], dtype=np.float64)
V23_TRANSLATION = np.array([-10.43, -14.0085, -0.163], dtype=np.float64)
GT_TOPICS = {"v1": "/leica/point/relative", "v23": "/leica/pose/absolute"}
SENSOR_TOPICS = {
    "/usb_cam/image_raw": "image",
    "/livox_mid360/lidar": "lidar_360",
    "/livox_avia/lidar": "livox_avia",
}
RADAR_TOPICS = {"/radar_pcl", "/radar_trk", "/radar_enhanced_pcl"}
AUDIO_TOPICS = {f"/audio{i}/audio": f"audio{i}.mp3" for i in range(1, 5)}


def stamp(msg, fallback_ns: int) -> float:
    header = getattr(msg, "header", None)
    clock = getattr(header, "stamp", None)
    sec = getattr(clock, "sec", getattr(clock, "secs", None))
    if sec is None:
        return fallback_ns / 1e9
    nanosec = getattr(clock, "nanosec", getattr(clock, "nsecs", 0))
    return float(sec) + float(nanosec) / 1e9


def image_array(msg) -> np.ndarray:
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, step)
    encoding = msg.encoding.lower()
    if encoding in ("bgr8", "rgb8"):
        image = rows[:, :w * 3].reshape(h, w, 3)
        if encoding == "rgb8":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif encoding in ("mono8", "8uc1"):
        image = rows[:, :w].reshape(h, w)
    else:
        raise ValueError(f"unsupported image encoding: {msg.encoding}")
    return np.ascontiguousarray(image)


def point_array(msg, kind: str) -> np.ndarray:
    array = np.asarray([[p.x, p.y, p.z] for p in msg.points],
                       dtype=np.float64).reshape(-1, 3)
    if kind in ("livox_avia", "radar_enhance_pcl"):
        array = array[:, [1, 2, 0]] * np.array([-1, -1, 1], dtype=np.float64)
    return np.asarray(array, dtype=np.float32)


def image_jpeg_bytes(message, quality: int) -> bytes:
    """Encode one ROS image as a compact BGR JPEG cache entry."""
    image = image_array(message)
    ok, encoded = cv2.imencode(
        ".jpg", image,
        [cv2.IMWRITE_JPEG_QUALITY, int(quality),
         cv2.IMWRITE_JPEG_OPTIMIZE, 1],
    )
    if not ok:
        raise ValueError("OpenCV could not encode image as JPEG")
    return encoded.tobytes()


def radar_report(topic: str, timestamp_ns: int, msg) -> dict:
    channels = {c.name: np.asarray(c.values, dtype=float)
                for c in msg.channels}
    points = []
    for index, point in enumerate(msg.points):
        item = {"position_sensor": [float(point.x), float(point.y),
                                    float(point.z)]}
        for name, values in channels.items():
            if index < len(values):
                item[name] = float(values[index])
        points.append(item)
    return {"topic": topic, "timestamp": stamp(msg, timestamp_ns),
            "frame_id": msg.header.frame_id, "points": points}


def gt_transform(position: np.ndarray, version: str) -> np.ndarray:
    if version == "v1":
        return position - GRID
    inverse = np.linalg.inv(V23_ROTATION)
    return inverse @ position - inverse @ V23_TRANSLATION


def read_ground_truth(path: Path, version: str,
                      limit: int | None = None) -> tuple[list[float], list[list[float]]]:
    topic = GT_TOPICS[version]
    store = get_typestore(Stores.ROS1_NOETIC)
    times: list[float] = []
    positions: list[list[float]] = []
    with Reader(path) as reader:
        for connection in reader.connections:
            store.register(get_types_from_msg(connection.msgdef.data,
                                               connection.msgtype))
        wanted = [c for c in reader.connections if c.topic == topic]
        if not wanted:
            raise ValueError(f"ground-truth topic {topic} missing in {path}")
        for connection, timestamp_ns, raw in reader.messages(connections=wanted):
            msg = store.deserialize_ros1(raw, connection.msgtype)
            point = (msg.point if version == "v1" else msg.pose.position)
            position = gt_transform(np.array([point.x, point.y, point.z],
                                             dtype=np.float64), version)
            times.append(timestamp_ns / 1e9)
            positions.append(position.tolist())
    order = np.argsort(times)
    ordered_times = [times[i] for i in order]
    ordered_positions = [positions[i] for i in order]
    if limit is not None:
        ordered_times = ordered_times[:limit]
        ordered_positions = ordered_positions[:limit]
    return ordered_times, ordered_positions


def npy_bytes(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


@dataclass
class NearestSelector:
    gt_times: list[float]
    tolerance: float
    emit: Callable[[float, object], None]
    previous_time: float | None = None
    previous_message: object | None = None
    next_index: int = 0
    emitted: set[str] | None = None
    selected: int = 0
    unique: int = 0

    def __post_init__(self) -> None:
        self.emitted = set()

    def push(self, timestamp: float, message: object) -> None:
        if self.previous_time is not None and timestamp < self.previous_time:
            raise ValueError("non-monotonic sensor timestamps")
        while (self.next_index < len(self.gt_times)
               and self.gt_times[self.next_index] <= timestamp):
            self._finalize(self.gt_times[self.next_index], timestamp, message)
            self.next_index += 1
        self.previous_time = timestamp
        self.previous_message = message

    def finish(self) -> None:
        if self.previous_time is None:
            return
        while self.next_index < len(self.gt_times):
            self._finalize(self.gt_times[self.next_index],
                           self.previous_time, self.previous_message)
            self.next_index += 1

    def _finalize(self, target: float, current_time: float,
                  current_message: object) -> None:
        candidates = []
        if self.previous_time is not None and self.previous_message is not None:
            candidates.append((abs(self.previous_time - target),
                               self.previous_time, self.previous_message))
        candidates.append((abs(current_time - target), current_time,
                           current_message))
        distance, selected_time, selected_message = min(candidates,
                                                        key=lambda x: x[0])
        if distance > self.tolerance:
            return
        key = f"{selected_time:.6f}"
        if key not in self.emitted:
            self.emit(selected_time, selected_message)
            self.emitted.add(key)
            self.unique += 1
        self.selected += 1


def write_audio(message, handle, index_handle, timestamp_ns: int,
                offset: int) -> int:
    payload = np.asarray(message.data, dtype=np.uint8).tobytes()
    handle.write(payload)
    index_handle.write(json.dumps({"timestamp": timestamp_ns / 1e9,
                                   "offset": offset, "length": len(payload)},
                                  separators=(",", ":")) + "\n")
    return offset + len(payload)


def run(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    gt_times, gt_positions = read_ground_truth(
        Path(args.ground_truth_bag), args.gt_version, args.max_ground_truth)
    if not gt_times:
        raise ValueError("ground truth is empty")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cache_path = output / "sensor_cache.zip"
    bag_dir = output / "bag"
    bag_dir.mkdir()
    radar_path = bag_dir / "radar_reports.jsonl"
    audio_files = {topic: (bag_dir / filename).open("wb")
                   for topic, filename in AUDIO_TOPICS.items()}
    audio_indices = {
        topic: (bag_dir / filename.replace(".mp3", ".jsonl")).open(
            "w", encoding="utf-8")
        for topic, filename in AUDIO_TOPICS.items()
    }
    offsets = {topic: 0 for topic in AUDIO_TOPICS}
    store = get_typestore(Stores.ROS1_NOETIC)
    sensor_states: dict[str, NearestSelector] = {}
    radar_states: dict[str, NearestSelector] = {}
    counts: dict[str, int] = {}
    with zipfile.ZipFile(cache_path, "w", allowZip64=True) as archive:
        for timestamp, position in zip(gt_times, gt_positions, strict=True):
            archive.writestr(
                f"{args.sequence}/ground_truth/{timestamp:.6f}.npy",
                npy_bytes(np.asarray(position, dtype=np.float64)),
                compress_type=zipfile.ZIP_STORED)
        with Reader(Path(args.sensor_bag)) as reader, \
                radar_path.open("w", encoding="utf-8") as radar_out:
            for connection in reader.connections:
                store.register(get_types_from_msg(connection.msgdef.data,
                                                   connection.msgtype))
            wanted_connections = [
                connection for connection in reader.connections
                if connection.topic in SENSOR_TOPICS
                or connection.topic in RADAR_TOPICS
                or connection.topic in AUDIO_TOPICS
            ]
            for connection, timestamp_ns, raw in reader.messages(
                    connections=wanted_connections):
                if timestamp_ns / 1e9 > gt_times[-1] + max(0.6, args.tolerance):
                    break
                topic = connection.topic
                counts[topic] = counts.get(topic, 0) + 1
                if topic in AUDIO_TOPICS:
                    message = store.deserialize_ros1(raw, connection.msgtype)
                    offsets[topic] = write_audio(
                        message, audio_files[topic], audio_indices[topic],
                        timestamp_ns, offsets[topic])
                    continue
                if topic not in SENSOR_TOPICS and topic not in RADAR_TOPICS:
                    continue
                message = store.deserialize_ros1(raw, connection.msgtype)
                timestamp = stamp(message, timestamp_ns)
                if topic in SENSOR_TOPICS:
                    kind = SENSOR_TOPICS[topic]
                    if kind not in sensor_states:
                        conversion = (image_array if kind == "image"
                                      else lambda msg, k=kind: point_array(msg, k))
                        def emit_sensor(selected_time, selected_message,
                                        k=kind, convert=conversion):
                            if k == "image" and args.image_codec == "jpg":
                                name = (f"{args.sequence}/{k}/"
                                        f"{selected_time:.6f}.jpg")
                                payload = image_jpeg_bytes(
                                    selected_message, args.image_quality)
                            else:
                                name = (f"{args.sequence}/{k}/"
                                        f"{selected_time:.6f}.npy")
                                payload = npy_bytes(convert(selected_message))
                            archive.writestr(
                                name, payload, compress_type=zipfile.ZIP_STORED)
                        sensor_states[kind] = NearestSelector(
                            gt_times, args.tolerance, emit_sensor)
                    sensor_states[kind].push(timestamp, message)
                else:
                    if topic not in radar_states:
                        def emit_radar(selected_time, selected_message,
                                       radar_topic=topic):
                            report = radar_report(
                                radar_topic, round(selected_time * 1e9),
                                selected_message)
                            radar_out.write(json.dumps(
                                report, separators=(",", ":")) + "\n")
                        radar_states[topic] = NearestSelector(
                            gt_times, args.tolerance, emit_radar)
                    radar_states[topic].push(timestamp, message)
            for state in (*sensor_states.values(), *radar_states.values()):
                state.finish()
    for handle in (*audio_files.values(), *audio_indices.values()):
        handle.close()
    result = {
        "sequence": args.sequence,
        "ground_truth_rows": len(gt_times),
        "sensor_message_counts": counts,
        "selected_sensor_rows": {
            kind: {"matched_ground_truth": state.selected,
                   "unique_reports": state.unique}
            for kind, state in sensor_states.items()},
        "selected_radar_rows": {
            topic: {"matched_ground_truth": state.selected,
                    "unique_reports": state.unique}
            for topic, state in radar_states.items()},
        "cache": str(cache_path),
        "radar_reports": str(radar_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output / "fast_extract.json").write_text(json.dumps(result, indent=2),
                                               encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sensor_bag")
    parser.add_argument("ground_truth_bag")
    parser.add_argument("output")
    parser.add_argument("sequence")
    parser.add_argument("--gt-version", choices=("v1", "v23"), default="v1")
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--max-ground-truth", type=int)
    parser.add_argument("--image-codec", choices=("jpg", "npy"), default="jpg")
    parser.add_argument("--image-quality", type=int, default=95)
    args = parser.parse_args()
    if not 1 <= args.image_quality <= 100:
        parser.error("--image-quality must be between 1 and 100")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
