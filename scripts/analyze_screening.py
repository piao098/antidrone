from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "research" / "literature_catalog.csv"
SCREENED = ROOT / "research" / "abstract_screened_360.csv"
REPORT = ROOT / "research" / "taxonomy_report.md"

FAMILIES = {
    "kalman_bayesian": ["kalman", "bayesian", "particle filter", "information filter", "state-space"],
    "random_finite_set": ["phd filter", "random finite set", "multi-bernoulli", "labeled multi-bernoulli", "pmbm"],
    "attention_transformer": ["attention", "transformer", "cross-attention", "self-attention"],
    "graph_neural_network": ["graph neural", "graph convolution", "message passing network", "gnn"],
    "recurrent_temporal": ["lstm", "gru", "recurrent neural", "temporal convolution"],
    "deep_neural_general": ["deep learning", "neural network", "learning-based", "end-to-end", "cnn"],
    "evidential_ds": ["evidential", "dempster-shafer", "dempster shafer", "subjective logic", "belief function"],
    "covariance_intersection": ["covariance intersection", "unknown correlation", "cross-covariance"],
    "fuzzy_optimization": ["fuzzy", "genetic algorithm", "particle swarm", "optimization-based"],
}

RELIABILITY = {
    "uncertainty_calibration": ["uncertainty", "calibration", "negative log-likelihood", "expected calibration error"],
    "noise_covariance_learning": ["covariance", "measurement noise", "process noise", "noise estimation"],
    "missing_dropout": ["missing modality", "missing sensor", "sensor dropout", "intermittent", "unavailable sensor"],
    "fault_outlier_attack": ["fault", "outlier", "anomaly", "sensor failure", "attack", "spoof"],
    "conflict_correlation": ["conflict", "contradiction", "correlation", "dependent estimates", "unknown correlation"],
    "selection_gating_weight": ["sensor selection", "gating", "adaptive weight", "attention weight", "modality weight"],
    "counterfactual_contribution": ["counterfactual", "shapley", "marginal contribution", "value of information", "leave-one-out"],
    "future_failure_risk": ["future risk", "failure prediction", "track loss", "risk prediction", "future trajectory error"],
}

FUSION_LEVELS = {
    "raw_early": ["raw data", "early fusion", "point cloud fusion", "pixel-level"],
    "feature_middle": ["feature fusion", "intermediate fusion", "feature-level", "latent representation"],
    "decision_late": ["decision fusion", "late fusion", "decision-level", "detection-level"],
    "track_state": ["track-to-track", "track fusion", "state estimate", "state estimation", "trajectory fusion"],
}

METRICS = {
    "position_rmse": ["rmse", "root mean square error", "position error", "localization error"],
    "tracking_metrics": ["mota", "hota", "idf1", "ospa", "gospa", "track accuracy"],
    "detection_metrics": ["map", "average precision", "precision", "recall", "f1-score", "f1 score"],
    "probabilistic_metrics": ["negative log-likelihood", "nll", "nees", "ece", "calibration error", "brier"],
    "failure_ranking": ["auroc", "auc", "auprc", "risk-coverage", "coverage risk"],
    "runtime_latency": ["latency", "runtime", "frames per second", "fps", "real-time"],
}

DATASETS = [
    "anti-uav", "dut anti-uav", "drone-vs-bird", "drone vs bird", "mav-vid",
    "visdrone", "uavdt", "rdd2020", "radar drone dataset", "radet",
    "nuscenes", "kitti", "waymo", "radiate", "vod", "astyx",
]


def tags(text: str, mapping: dict[str, list[str]]) -> list[str]:
    low = text.lower()
    return [name for name, terms in mapping.items() if any(term in low for term in terms)]


def choose(rows: list[dict], total: int = 360) -> list[dict]:
    # Preserve all direct counter-UAV fusion papers, then balance method evidence.
    selected = []
    seen = set()
    quotas = {
        "A_direct_counter_uav_fusion": 80,
        "B_counter_uav_perception": 30,
        "C_reliable_multisensor_tracking": 150,
        "D_neural_multisensor_tracking": 70,
        "E_classical_multisensor_tracking": 30,
        "F_reliability_transfer": 80,
    }
    for category, quota in quotas.items():
        for row in rows:
            if len([r for r in selected if r["category"] == category]) >= quota:
                break
            key = row["doi"] or row["openalex_id"]
            if row["category"] == category and key not in seen:
                selected.append(row)
                seen.add(key)
    for row in rows:
        if len(selected) >= total:
            break
        key = row["doi"] or row["openalex_id"]
        if key not in seen and row["category"] != "G_background":
            selected.append(row)
            seen.add(key)
    return selected[:total]


def main() -> None:
    with CATALOG.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = choose(rows)
    coded = []
    for index, row in enumerate(selected, 1):
        text = f"{row['title']} {row['abstract']}"
        found_datasets = [name for name in DATASETS if name in text.lower()]
        item = dict(row)
        item.update({
            "screen_id": f"S{index:03d}",
            "model_families": ";".join(tags(text, FAMILIES)),
            "fusion_levels": ";".join(tags(text, FUSION_LEVELS)),
            "reliability_mechanisms": ";".join(tags(text, RELIABILITY)),
            "metrics_mentioned": ";".join(tags(text, METRICS)),
            "datasets_mentioned": ";".join(found_datasets),
            "evidence_level": "title_and_abstract",
            "manual_review_status": "pending_method_results_check",
        })
        coded.append(item)

    fields = list(coded[0].keys())
    with SCREENED.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(coded)

    category_counts = Counter(row["category"] for row in coded)
    family_counts = Counter(tag for row in coded for tag in row["model_families"].split(";") if tag)
    reliability_counts = Counter(tag for row in coded for tag in row["reliability_mechanisms"].split(";") if tag)
    fusion_counts = Counter(tag for row in coded for tag in row["fusion_levels"].split(";") if tag)
    metric_counts = Counter(tag for row in coded for tag in row["metrics_mentioned"].split(";") if tag)
    dataset_counts = Counter(tag for row in coded for tag in row["datasets_mentioned"].split(";") if tag)

    nearest = [row for row in coded if "counterfactual_contribution" in row["reliability_mechanisms"]]
    future = [row for row in coded if "future_failure_risk" in row["reliability_mechanisms"]]
    direct_neural = [row for row in coded if row["direct_counter_uav"] == "1" and row["neural"] == "1" and row["fusion"] == "1"]
    probabilistic = [row for row in coded if "probabilistic_metrics" in row["metrics_mentioned"]]

    with REPORT.open("w", encoding="utf-8") as handle:
        handle.write("# 360篇摘要结构化筛选报告\n\n")
        handle.write("## 证据范围\n\n")
        handle.write(f"本轮逐条编码 {len(coded)} 篇题名与摘要。自动标注用于建立候选矩阵，不能替代方法和实验全文核验。\n\n")
        for title, counts in [
            ("场景类别", category_counts),
            ("模型家族", family_counts),
            ("可靠性机制", reliability_counts),
            ("融合层级", fusion_counts),
            ("摘要明确提及的指标", metric_counts),
            ("摘要明确提及的数据集", dataset_counts),
        ]:
            handle.write(f"## {title}\n\n")
            for name, count in counts.most_common():
                handle.write(f"- {name}: {count}\n")
            handle.write("\n")
        handle.write("## 与拟议创新最接近的摘要命中\n\n")
        handle.write(f"- 反事实/Shapley/边际贡献/信息价值：{len(nearest)} 篇\n")
        handle.write(f"- 未来失败/航迹丢失/风险预测：{len(future)} 篇\n")
        handle.write(f"- 直接反无人机 + 融合 + 神经网络：{len(direct_neural)} 篇\n")
        handle.write(f"- 摘要明确提及 NLL/NEES/ECE/Brier：{len(probabilistic)} 篇\n\n")
        for label, items in [
            ("边际贡献相关候选", nearest),
            ("未来风险相关候选", future),
            ("直接反无人机神经融合候选", direct_neural[:30]),
        ]:
            handle.write(f"### {label}\n\n")
            for row in items[:40]:
                handle.write(f"- {row['year']} | {row['title']} | {row['doi'] or row['openalex_id']}\n")
            if not items:
                handle.write("- 当前摘要集无明确命中；需扩大同义词和全文方法检索。\n")
            handle.write("\n")

    print({
        "coded_abstracts": len(coded),
        "category_counts": dict(category_counts),
        "model_families": dict(family_counts),
        "reliability_mechanisms": dict(reliability_counts),
        "fusion_levels": dict(fusion_counts),
        "metric_mentions": dict(metric_counts),
        "counterfactual_candidates": len(nearest),
        "future_risk_candidates": len(future),
        "direct_neural_fusion": len(direct_neural),
        "probabilistic_metric_mentions": len(probabilistic),
    })


if __name__ == "__main__":
    main()
