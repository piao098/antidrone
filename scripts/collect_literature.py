from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research"
RAW = OUT / "openalex_raw.json"
CATALOG = OUT / "literature_catalog.csv"
SUMMARY = OUT / "screening_summary.md"
RETRIEVED = "2026-12-02"

QUERIES = [
    "counter UAV multimodal sensor fusion detection tracking",
    "anti drone radar camera fusion detection tracking",
    "UAV detection radar infrared electro optical sensor fusion",
    "drone tracking radar camera lidar fusion",
    "small aerial target multimodal detection fusion",
    "multi sensor target tracking deep learning fusion",
    "neural network track to track fusion target tracking",
    "neural Kalman filter multi sensor state estimation",
    "selective sensor fusion state estimation neural network",
    "asynchronous multi sensor fusion target tracking",
    "uncertainty aware multimodal sensor fusion object detection",
    "evidential deep learning multimodal sensor fusion",
    "missing modality robust multimodal sensor fusion",
    "sensor reliability learning multimodal fusion",
    "fault tolerant multisensor fusion neural network tracking",
    "unknown correlation track fusion covariance intersection learning",
    "graph neural network multisensor data fusion tracking",
    "transformer multisensor fusion target tracking",
    "value of information sensor selection target tracking",
    "Shapley value sensor contribution multimodal fusion",
    "counterfactual sensor contribution multimodal fusion",
    "future trajectory risk prediction sensor fusion tracking",
]

DIRECT = {
    "counter-uav", "counter uav", "counter-drone", "counter drone", "anti-uav",
    "anti uav", "anti-drone", "anti drone", "drone detection", "drone tracking",
    "uav detection", "uav tracking", "unmanned aerial vehicle detection",
    "small aerial target", "low altitude target",
}
FUSION = {
    "sensor fusion", "multisensor", "multi-sensor", "multimodal", "multi-modal",
    "track-to-track", "track to track", "data fusion", "information fusion",
    "radar-camera", "camera-radar", "radar camera", "radar vision",
}
TRACKING = {
    "tracking", "state estimation", "trajectory", "localization", "kalman",
    "association", "filtering", "track fusion", "object detection",
}
RELIABILITY = {
    "uncertainty", "reliability", "confidence", "robust", "fault", "failure",
    "missing modality", "sensor selection", "covariance", "calibration",
    "out-of-distribution", "correlation", "conflict", "evidential",
}
NEURAL = {
    "neural", "deep learning", "transformer", "graph neural", "attention",
    "learned", "learning-based", "end-to-end", "lstm", "gru", "cnn",
}


def abstract_text(inv: dict | None) -> str:
    if not inv:
        return ""
    positions = []
    for word, indices in inv.items():
        positions.extend((i, word) for i in indices)
    positions.sort()
    return " ".join(word for _, word in positions)


def fetch(query: str, cursor: str = "*") -> dict:
    params = {
        "search": query,
        "filter": "from_publication_date:2015-01-01,to_publication_date:2026-12-02,has_abstract:true",
        "per-page": "200",
        "cursor": cursor,
        "mailto": "literature-review@example.com",
    }
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "antidrone-literature-review/1.0"})
    last_error = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                return json.load(response)
        except Exception as exc:  # network retry boundary
            last_error = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"OpenAlex request failed for {query!r}: {last_error}")


def key_for(work: dict) -> str:
    doi = (work.get("doi") or "").lower().strip()
    return doi or work["id"]


def contains_any(text: str, terms: set[str]) -> int:
    return sum(1 for term in terms if term in text)


def score(work: dict) -> tuple[int, dict[str, bool]]:
    title = (work.get("title") or "").lower()
    abstract = abstract_text(work.get("abstract_inverted_index")).lower()
    text = f"{title} {abstract}"
    direct = contains_any(text, DIRECT)
    fusion = contains_any(text, FUSION)
    tracking = contains_any(text, TRACKING)
    reliability = contains_any(text, RELIABILITY)
    neural = contains_any(text, NEURAL)
    title_bonus = 0
    title_bonus += 8 * contains_any(title, DIRECT)
    title_bonus += 5 * contains_any(title, FUSION)
    title_bonus += 3 * contains_any(title, TRACKING)
    title_bonus += 3 * contains_any(title, RELIABILITY)
    title_bonus += 2 * contains_any(title, NEURAL)
    value = title_bonus + 6 * direct + 5 * fusion + 3 * tracking + 3 * reliability + 2 * neural
    if direct and fusion:
        value += 12
    if fusion and tracking:
        value += 7
    if fusion and reliability:
        value += 7
    if fusion and neural:
        value += 5
    flags = {
        "direct_counter_uav": bool(direct),
        "fusion": bool(fusion),
        "tracking_or_detection": bool(tracking),
        "reliability": bool(reliability),
        "neural": bool(neural),
    }
    return value, flags


def classify(text: str, flags: dict[str, bool]) -> str:
    text = text.lower()
    if flags["direct_counter_uav"] and flags["fusion"]:
        return "A_direct_counter_uav_fusion"
    if flags["direct_counter_uav"]:
        return "B_counter_uav_perception"
    if flags["fusion"] and flags["tracking_or_detection"] and flags["reliability"]:
        return "C_reliable_multisensor_tracking"
    if flags["fusion"] and flags["tracking_or_detection"] and flags["neural"]:
        return "D_neural_multisensor_tracking"
    if flags["fusion"] and flags["tracking_or_detection"]:
        return "E_classical_multisensor_tracking"
    if flags["fusion"] and flags["reliability"]:
        return "F_reliability_transfer"
    return "G_background"


def venue_name(work: dict) -> str:
    source = ((work.get("primary_location") or {}).get("source") or {})
    return source.get("display_name") or ""


def authors(work: dict) -> str:
    names = []
    for item in work.get("authorships") or []:
        name = (item.get("author") or {}).get("display_name")
        if name:
            names.append(name)
    return "; ".join(names[:12])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    by_key: dict[str, dict] = {}
    query_counts = {}
    for index, query in enumerate(QUERIES, 1):
        payload = fetch(query)
        results = payload.get("results", [])
        query_counts[query] = len(results)
        for work in results:
            key = key_for(work)
            record = by_key.setdefault(key, {"work": work, "queries": []})
            record["queries"].append(query)
        print(f"[{index:02d}/{len(QUERIES)}] {len(results):3d} results; {len(by_key):4d} unique")

    RAW.write_text(
        json.dumps({"retrieved": RETRIEVED, "query_counts": query_counts, "records": list(by_key.values())}, ensure_ascii=False),
        encoding="utf-8",
    )

    rows = []
    for record in by_key.values():
        work = record["work"]
        abstract = abstract_text(work.get("abstract_inverted_index"))
        relevance, flags = score(work)
        combined = f"{work.get('title') or ''} {abstract}"
        category = classify(combined, flags)
        rows.append({
            "relevance_score": relevance,
            "category": category,
            **{name: int(value) for name, value in flags.items()},
            "year": work.get("publication_year") or "",
            "title": work.get("title") or "",
            "authors": authors(work),
            "venue": venue_name(work),
            "type": work.get("type") or "",
            "cited_by_count": work.get("cited_by_count") or 0,
            "doi": work.get("doi") or "",
            "openalex_id": work.get("id") or "",
            "abstract": re.sub(r"\s+", " ", abstract).strip(),
            "matched_queries": " | ".join(record["queries"]),
            "retrieved_date": RETRIEVED,
        })
    rows.sort(key=lambda row: (row["relevance_score"], row["cited_by_count"]), reverse=True)

    fields = list(rows[0].keys()) if rows else []
    with CATALOG.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    screened = [row for row in rows if row["relevance_score"] >= 18 and row["category"] != "G_background"]
    priority = screened[:500]
    categories = Counter(row["category"] for row in priority)
    years = Counter(str(row["year"]) for row in priority)
    neural_count = sum(row["neural"] for row in priority)
    direct_count = sum(row["direct_counter_uav"] for row in priority)
    reliability_count = sum(row["reliability"] for row in priority)
    with SUMMARY.open("w", encoding="utf-8") as handle:
        handle.write("# 多模态反无人机输出级融合文献初筛\n\n")
        handle.write(f"- 检索日期：{RETRIEVED}\n")
        handle.write(f"- OpenAlex 检索式：{len(QUERIES)} 组\n")
        handle.write(f"- 有摘要的去重记录：{len(rows)} 篇\n")
        handle.write(f"- 达到主题相关阈值的记录：{len(screened)} 篇\n")
        handle.write(f"- 当前优先摘要筛选集：{len(priority)} 篇\n")
        handle.write(f"- 直接反无人机/UAV感知：{direct_count} 篇\n")
        handle.write(f"- 神经网络/学习方法：{neural_count} 篇\n")
        handle.write(f"- 明确涉及可靠性/不确定性/故障：{reliability_count} 篇\n\n")
        handle.write("## 分类统计\n\n")
        for name, count in categories.most_common():
            handle.write(f"- {name}: {count}\n")
        handle.write("\n## 年份统计\n\n")
        for year, count in sorted(years.items(), reverse=True):
            handle.write(f"- {year}: {count}\n")
        handle.write("\n## 证据边界\n\n")
        handle.write("本文件只证明完成了元数据检索、去重和摘要可用性筛选，不等同于全文精读。后续需对优先集逐篇进行摘要编码，并对最接近方法读取方法与实验结果。\n")

    print(json.dumps({
        "unique_with_abstract": len(rows),
        "topic_screened": len(screened),
        "priority_abstract_set": len(priority),
        "direct_counter_uav": direct_count,
        "neural": neural_count,
        "reliability": reliability_count,
        "category_counts": categories,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
