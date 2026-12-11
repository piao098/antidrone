"""Extract radar reports and four MP3 streams from an MMAUD ROS1 bag."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

AUDIO_TOPICS = {f"/audio{i}/audio": f"audio{i}.mp3" for i in range(1, 5)}
RADAR_TOPICS = {"/radar_pcl", "/radar_trk", "/radar_enhanced_pcl"}


def stamp(header, fallback_ns: int) -> float:
    try:
        return float(header.stamp.sec) + float(header.stamp.nanosec) / 1e9
    except AttributeError:
        return fallback_ns / 1e9


def pointcloud_report(topic: str, timestamp_ns: int, msg) -> dict:
    channels = {c.name: np.asarray(c.values, dtype=float) for c in msg.channels}
    points = []
    for i, point in enumerate(msg.points):
        item = {"position_sensor": [float(point.x), float(point.y), float(point.z)]}
        for name, values in channels.items():
            if i < len(values):
                item[name] = float(values[i])
        points.append(item)
    return {"topic": topic, "timestamp": stamp(msg.header, timestamp_ns),
            "frame_id": msg.header.frame_id, "points": points}


def run(bag: str, output_dir: str) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    radar_path = out / "radar_reports.jsonl"
    audio_files = {topic: (out / filename).open("wb") for topic, filename in AUDIO_TOPICS.items()}
    audio_index = {
        topic: (out / filename.replace(".mp3", ".jsonl")).open("w", encoding="utf-8")
        for topic, filename in AUDIO_TOPICS.items()
    }
    counts = {topic: 0 for topic in (*AUDIO_TOPICS, *RADAR_TOPICS)}
    byte_counts = {topic: 0 for topic in AUDIO_TOPICS}
    store = get_typestore(Stores.ROS1_NOETIC)
    try:
        with Reader(Path(bag)) as reader, radar_path.open("w", encoding="utf-8") as radar_out:
            for connection in reader.connections:
                store.register(get_types_from_msg(connection.msgdef.data, connection.msgtype))
            wanted = [connection for connection in reader.connections if connection.topic in counts]
            for connection, timestamp_ns, raw in reader.messages(connections=wanted):
                msg = store.deserialize_ros1(raw, connection.msgtype)
                if connection.topic in AUDIO_TOPICS:
                    payload = np.asarray(msg.data, dtype=np.uint8).tobytes()
                    offset = byte_counts[connection.topic]
                    audio_files[connection.topic].write(payload)
                    audio_index[connection.topic].write(json.dumps({
                        "timestamp": timestamp_ns / 1e9, "offset": offset,
                        "length": len(payload)}, separators=(",", ":")) + "\n")
                    byte_counts[connection.topic] += len(payload)
                else:
                    radar_out.write(json.dumps(
                        pointcloud_report(connection.topic, timestamp_ns, msg),
                        separators=(",", ":")) + "\n")
                counts[connection.topic] += 1
    finally:
        for handle in (*audio_files.values(), *audio_index.values()):
            handle.close()
    result = {"counts": counts, "audio_bytes": byte_counts,
              "radar_jsonl": str(radar_path)}
    (out / "bag_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bag")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    print(json.dumps(run(args.bag, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
