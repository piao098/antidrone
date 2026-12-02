from __future__ import annotations

import csv
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
PDF_DIR = RESEARCH / "pdfs"
TEXT_DIR = RESEARCH / "texts"
LOG = RESEARCH / "pdf_log.csv"
QUEUE = RESEARCH / "deep_queue.csv"
HITS = RESEARCH / "fulltext_hits.md"

TERMS = {
    "metrics": ["MOTA", "HOTA", "IDF1", "RMSE", "NLL", "NEES", "mAP", "precision", "recall", "F1", "FPS", "latency"],
    "datasets": ["Anti-UAV", "DUT Anti-UAV", "Drone-vs-Bird", "RGBT-Tiny", "VTUAV", "nuScenes", "KITTI"],
    "degradation": ["missing", "dropout", "noise", "misalignment", "asynchronous", "delay", "fault", "occlusion", "weather", "conflict"],
    "uncertainty": ["uncertainty", "calibration", "covariance", "confidence", "evidential", "Dempster", "belief"],
    "results": ["outperform", "improve", "ablation", "baseline", "state-of-the-art", "compared with"],
}


def extract(pdf: Path, target: Path) -> str:
    result = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), str(target)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"pdftotext failed: {pdf.name}")
    return target.read_text(encoding="utf-8", errors="replace")


def snippets(text: str, terms: list[str], limit: int = 6) -> list[str]:
    compact = re.sub(r"[ \t]+", " ", text)
    compact = re.sub(r"\n{3,}", "\n\n", compact)
    found = []
    seen = set()
    pattern = re.compile("|".join(re.escape(term) for term in terms), re.I)
    for match in pattern.finditer(compact):
        start = max(0, match.start() - 240)
        end = min(len(compact), match.end() + 420)
        snippet = re.sub(r"\s+", " ", compact[start:end]).strip()
        key = snippet[:100]
        if key in seen:
            continue
        seen.add(key)
        found.append(snippet)
        if len(found) >= limit:
            break
    return found


def main() -> None:
    TEXT_DIR.mkdir(exist_ok=True)
    with LOG.open(encoding="utf-8-sig", newline="") as handle:
        logs = list(csv.DictReader(handle))
    with QUEUE.open(encoding="utf-8-sig", newline="") as handle:
        queue = {row["deep_id"]: row for row in csv.DictReader(handle)}

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if len(pdfs) != len(logs):
        raise RuntimeError(f"PDF/log mismatch: {len(pdfs)} PDFs vs {len(logs)} log rows")

    sections = ["# 首批全文证据定位", "", f"共提取 {len(pdfs)} 篇公开全文。以下是关键词定位结果，不替代人工解释。", ""]
    for pdf, log in zip(pdfs, logs):
        deep_id = log["deep_id"]
        row = queue[deep_id]
        text_path = TEXT_DIR / f"{deep_id}.txt"
        text = extract(pdf, text_path)
        sections.extend([
            f"## {deep_id} {row['title']}",
            "",
            f"- DOI: {row['doi'] or row['openalex_id']}",
            f"- 正文字符数: {len(text)}",
            "",
        ])
        for group, group_terms in TERMS.items():
            found = snippets(text, group_terms)
            sections.append(f"### {group}")
            sections.append("")
            if found:
                sections.extend(f"- {item}" for item in found)
            else:
                sections.append("- 未定位到明确关键词段落。")
            sections.append("")
    HITS.write_text("\n".join(sections), encoding="utf-8")
    print({"pdfs_extracted": len(pdfs), "text_files": len(list(TEXT_DIR.glob('*.txt'))), "hits_file": str(HITS)})


if __name__ == "__main__":
    main()
