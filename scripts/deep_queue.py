from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
SCREENED = RESEARCH / "abstract_screened_360.csv"
RAW = RESEARCH / "openalex_raw.json"
QUEUE = RESEARCH / "deep_queue.csv"
PDF_DIR = RESEARCH / "pdfs"
DOWNLOAD_LOG = RESEARCH / "pdf_log.csv"

SEED_DOIS = {
    "https://doi.org/10.1109/tsp.2022.3158588",  # KalmanNet
    "https://doi.org/10.1109/tnnls.2022.3176677",  # SelectFusion
    "https://doi.org/10.1016/j.inffus.2024.102750",  # IFNet
    "https://doi.org/10.1186/s42492-025-00200-2",  # GNN-tracker
    "https://doi.org/10.48550/arxiv.2609.01742",  # Anti-UAV EDL
    "https://doi.org/10.48550/arxiv.2608.29235",  # uncertainty-aware anti-UAV
}

REVIEW_WORDS = ("review", "survey", "bibliometric", "systematic review")
OUTPUT_LEVEL_WORDS = (
    "track-to-track", "track fusion", "state estimation", "state estimate",
    "trajectory fusion", "decision fusion", "decision-level", "detection-level",
)
DEGRADATION_WORDS = (
    "missing", "dropout", "fault", "outlier", "uncertainty", "covariance",
    "asynchronous", "delay", "conflict", "correlation", "noise", "robust",
)


def norm_doi(value: str) -> str:
    value = value.strip().lower()
    if not value:
        return ""
    if value.startswith("10."):
        return "https://doi.org/" + value
    return value


def queue_score(row: dict[str, str]) -> int:
    text = f"{row['title']} {row['abstract']}".lower()
    score = int(row["relevance_score"])
    score += 40 * int(row["direct_counter_uav"])
    score += 20 * int(row["fusion"])
    score += 15 * int(row["neural"])
    score += 15 * int(row["reliability"])
    score += 12 * any(word in text for word in OUTPUT_LEVEL_WORDS)
    score += 10 * any(word in text for word in DEGRADATION_WORDS)
    score += 50 * (norm_doi(row["doi"]) in SEED_DOIS)
    score -= 25 * any(word in row["title"].lower() for word in REVIEW_WORDS)
    return score


def select_queue(rows: list[dict[str, str]], size: int = 90) -> list[dict[str, str]]:
    for row in rows:
        row["deep_score"] = str(queue_score(row))
    rows.sort(key=lambda row: (int(row["deep_score"]), int(row["cited_by_count"])), reverse=True)

    selected: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(row: dict[str, str]) -> None:
        key = norm_doi(row["doi"]) or row["openalex_id"]
        if key not in seen:
            selected.append(row)
            seen.add(key)

    # Exact seeds first if present, followed by a balanced evidence set.
    for row in rows:
        if norm_doi(row["doi"]) in SEED_DOIS:
            add(row)
    strata = [
        (lambda r: r["direct_counter_uav"] == "1" and r["fusion"] == "1" and r["neural"] == "1", 30),
        (lambda r: r["direct_counter_uav"] == "1" and r["fusion"] == "1", 20),
        (lambda r: r["reliability"] == "1" and r["neural"] == "1", 20),
        (lambda r: "track_state" in r["fusion_levels"], 15),
        (lambda r: "kalman_bayesian" in r["model_families"], 15),
        (lambda r: any(word in r["title"].lower() for word in REVIEW_WORDS), 8),
    ]
    for predicate, quota in strata:
        before = len(selected)
        for row in rows:
            if len(selected) - before >= quota:
                break
            if predicate(row):
                add(row)
    for row in rows:
        if len(selected) >= size:
            break
        add(row)
    return selected[:size]


def pdf_candidates(work: dict) -> list[str]:
    urls: list[str] = []
    for location in [work.get("best_oa_location"), work.get("primary_location"), *(work.get("locations") or [])]:
        if not location:
            continue
        url = location.get("pdf_url")
        if url and url not in urls:
            urls.append(url)
    doi = norm_doi(work.get("doi") or "")
    arxiv = re.search(r"arxiv\.(\d{4}\.\d{4,5})", doi)
    if arxiv:
        urls.insert(0, f"https://arxiv.org/pdf/{arxiv.group(1)}")
    return urls


def safe_name(row: dict[str, str], index: int) -> str:
    ident = norm_doi(row["doi"]) or row["openalex_id"]
    digest = hashlib.sha1(ident.encode("utf-8")).hexdigest()[:8]
    return f"p{index:03d}_{digest}.pdf"


def download(url: str, destination: Path) -> tuple[bool, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 antidrone-review/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            content_type = response.headers.get("Content-Type", "")
            data = response.read(50 * 1024 * 1024 + 1)
        if len(data) > 50 * 1024 * 1024:
            return False, "over_50mb"
        if not data.startswith(b"%PDF"):
            return False, f"not_pdf:{content_type}"
        destination.write_bytes(data)
        return True, f"ok:{len(data)}"
    except Exception as exc:
        return False, f"error:{type(exc).__name__}:{exc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=90)
    parser.add_argument("--download-limit", type=int, default=0)
    args = parser.parse_args()

    with SCREENED.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    queue = select_queue(rows, args.size)
    for index, row in enumerate(queue, 1):
        row["deep_id"] = f"D{index:03d}"
        row["review_stage"] = "queued"

    fields = ["deep_id", "deep_score", "review_stage"] + [key for key in queue[0] if key not in {"deep_id", "deep_score", "review_stage"}]
    with QUEUE.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(queue)

    raw = json.loads(RAW.read_text(encoding="utf-8"))
    work_by_id = {item["work"]["id"]: item["work"] for item in raw["records"]}
    PDF_DIR.mkdir(exist_ok=True)
    log_rows = []
    successes = 0
    for index, row in enumerate(queue, 1):
        if successes >= args.download_limit:
            break
        work = work_by_id.get(row["openalex_id"])
        candidates = pdf_candidates(work or {})
        result = "no_open_pdf"
        used_url = ""
        for url in candidates:
            used_url = url
            ok, result = download(url, PDF_DIR / safe_name(row, index))
            if ok:
                successes += 1
                break
        log_rows.append({
            "deep_id": row["deep_id"],
            "title": row["title"],
            "doi": row["doi"],
            "pdf_url": used_url,
            "result": result,
        })
    with DOWNLOAD_LOG.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["deep_id", "title", "doi", "pdf_url", "result"])
        writer.writeheader()
        writer.writerows(log_rows)

    direct = sum(row["direct_counter_uav"] == "1" for row in queue)
    neural = sum(row["neural"] == "1" for row in queue)
    reliability = sum(row["reliability"] == "1" for row in queue)
    print(json.dumps({
        "queue_size": len(queue),
        "direct_counter_uav": direct,
        "neural": neural,
        "reliability": reliability,
        "pdf_downloaded": successes,
        "download_attempt_records": len(log_rows),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
