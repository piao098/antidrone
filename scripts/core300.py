from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
CATALOG = RESEARCH / "literature_catalog.csv"
OUTPUT = RESEARCH / "core300.csv"
PACKETS = RESEARCH / "packets"

PHYSICAL = (
    "radar", "camera", "vision", "visual", "infrared", "thermal", "rgb", "lidar",
    "laser", "acoustic", "audio", "microphone", "radio frequency", "rf signal",
    "electro-optical", "imu", "inertial", "multisensor", "multi-sensor", "sensor fusion",
)
TARGET = (
    "tracking", "track fusion", "track-to-track", "state estimation", "trajectory",
    "localization", "object detection", "target detection", "data association",
)
DIRECT = (
    "counter-uav", "counter uav", "counter-drone", "counter drone", "anti-uav",
    "anti uav", "anti-drone", "anti drone", "drone detection", "drone tracking",
    "uav detection", "uav tracking", "unmanned aerial vehicle detection",
    "small aerial target", "low-altitude target", "low altitude target",
)
FUSION = (
    "sensor fusion", "multisensor", "multi-sensor", "multimodal", "multi-modal",
    "track fusion", "track-to-track", "information fusion", "data fusion",
    "decision fusion", "feature fusion", "fusion framework",
)
RELIABILITY = (
    "uncertainty", "reliability", "fault", "failure", "dropout", "missing modality",
    "missing sensor", "outlier", "robust", "covariance", "unknown correlation",
    "sensor selection", "adaptive fusion", "confidence", "evidential", "calibration",
    "asynchronous", "delay", "misalignment", "degradation",
)
NEURAL = (
    "neural", "deep learning", "transformer", "attention", "graph network", "graph neural",
    "lstm", "gru", "mamba", "learning-based", "learned fusion", "end-to-end",
)
OUTPUT_LEVEL = (
    "track-to-track", "track fusion", "state estimate", "state estimation", "trajectory fusion",
    "decision-level", "decision fusion", "detection-level", "bounding box", "object list",
)
EXCLUDE = (
    "wearable", "patient", "clinical", "health monitoring", "medical image", "brain",
    "emotion recognition", "sport performance", "human activity recognition", "crop yield",
    "predictive maintenance", "distribution assets", "battery state", "indoor positioning",
    "autonomous underwater", "manipulator", "microrobot", "nanorobot", "structural health",
)
FALSE_UAV = (
    "dronevehicle", "uav-borne", "uav based remote sensing", "uav-based remote sensing",
    "aerial image object detection", "vehicle detection in aerial", "from uav imagery",
)


def has(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def count(text: str, terms: tuple[str, ...]) -> int:
    return sum(term in text for term in terms)


def classify(row: dict[str, str]) -> tuple[str, int, str] | None:
    title = row["title"].lower()
    abstract = row["abstract"].lower()
    text = f"{title} {abstract}"
    if has(text, EXCLUDE):
        return None
    physical = has(text, PHYSICAL)
    target = has(text, TARGET)
    fusion = has(text, FUSION)
    direct = has(text, DIRECT)
    reliable = has(text, RELIABILITY)
    neural = has(text, NEURAL)
    output_level = has(text, OUTPUT_LEVEL)
    false_uav = has(text, FALSE_UAV)
    if not physical or not fusion:
        return None

    score = int(row["relevance_score"])
    score += 22 * direct + 14 * target + 12 * reliable + 10 * neural + 12 * output_level
    score += 3 * count(title, FUSION) + 5 * count(title, DIRECT) + 3 * count(title, TARGET)
    score -= 30 * false_uav
    score -= 12 * any(word in title for word in ("review", "survey", "bibliometric"))

    if direct and target and fusion and not false_uav:
        group = "A_direct_counter_uav"
        reason = "direct counter-UAV/UAV target perception with multiple sensor modalities"
    elif target and output_level:
        group = "B_output_track_fusion"
        reason = "transferable output/state/track-level multisensor fusion"
    elif target and reliable:
        group = "C_reliable_tracking"
        reason = "reliability, degradation, uncertainty, or fault-aware target fusion"
    elif target and neural:
        group = "D_neural_target_fusion"
        reason = "neural multisensor detection/tracking method"
    elif reliable and neural:
        group = "E_reliability_transfer"
        reason = "transferable learned reliability or missing-modality fusion"
    else:
        return None
    return group, score, reason


def select(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    candidates = []
    for row in rows:
        result = classify(row)
        if not result:
            continue
        group, score, reason = result
        item = dict(row)
        item.update({"core_group": group, "core_score": str(score), "include_reason": reason})
        candidates.append(item)
    candidates.sort(key=lambda row: (int(row["core_score"]), int(row["cited_by_count"])), reverse=True)

    quotas = {
        "A_direct_counter_uav": 75,
        "B_output_track_fusion": 80,
        "C_reliable_tracking": 65,
        "D_neural_target_fusion": 50,
        "E_reliability_transfer": 30,
    }
    selected = []
    seen = set()
    for group, quota in quotas.items():
        taken = 0
        for row in candidates:
            key = row["doi"] or row["openalex_id"]
            if row["core_group"] == group and key not in seen:
                selected.append(row)
                seen.add(key)
                taken += 1
                if taken >= quota:
                    break
    if len(selected) < 300:
        for row in candidates:
            key = row["doi"] or row["openalex_id"]
            if key not in seen:
                selected.append(row)
                seen.add(key)
                if len(selected) == 300:
                    break
    selected.sort(key=lambda row: (row["core_group"], -int(row["core_score"])))
    for index, row in enumerate(selected, 1):
        row["core_id"] = f"C{index:03d}"
        row["abstract_review"] = "pending"
        row["fulltext_review"] = "not_started"
    return selected


def write_packets(rows: list[dict[str, str]], packet_size: int = 25) -> None:
    PACKETS.mkdir(exist_ok=True)
    for old in PACKETS.glob("p*.md"):
        old.unlink()
    for start in range(0, len(rows), packet_size):
        packet = rows[start:start + packet_size]
        lines = [f"# Abstract packet {start // packet_size + 1:02d}", ""]
        for row in packet:
            lines.extend([
                f"## {row['core_id']} {row['title']}",
                "",
                f"- Group: {row['core_group']}",
                f"- Year: {row['year']}",
                f"- DOI/OpenAlex: {row['doi'] or row['openalex_id']}",
                f"- Neural flag: {row['neural']}; Reliability flag: {row['reliability']}",
                "",
                row["abstract"],
                "",
            ])
        (PACKETS / f"p{start // packet_size + 1:02d}.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    with CATALOG.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = select(rows)
    if len(selected) != 300:
        raise RuntimeError(f"Expected 300 papers, got {len(selected)}")
    fields = ["core_id", "core_group", "core_score", "include_reason", "abstract_review", "fulltext_review"] + [
        key for key in selected[0] if key not in {"core_id", "core_group", "core_score", "include_reason", "abstract_review", "fulltext_review"}
    ]
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    write_packets(selected)
    print({
        "selected": len(selected),
        "groups": dict(Counter(row["core_group"] for row in selected)),
        "neural": sum(row["neural"] == "1" for row in selected),
        "reliability": sum(row["reliability"] == "1" for row in selected),
        "packets": len(list(PACKETS.glob('p*.md'))),
    })


if __name__ == "__main__":
    main()
