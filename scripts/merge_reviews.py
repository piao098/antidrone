from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
CORE = RESEARCH / "core300.csv"
REVIEW_DIR = RESEARCH / "reviews"
MASTER = RESEARCH / "review_master.csv"


def main() -> None:
    with CORE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    reviews = {}
    for path in sorted(REVIEW_DIR.glob("r*.tsv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for item in csv.DictReader(handle, delimiter="\t"):
                core_id = item["core_id"]
                if core_id in reviews:
                    raise RuntimeError(f"Duplicate review for {core_id}")
                reviews[core_id] = item
    extra_fields = ["decision", "task_scope", "fusion_level", "quantitative_evidence", "judgment"]
    for row in rows:
        review = reviews.get(row["core_id"])
        if review:
            row["abstract_review"] = "reviewed"
            for field in extra_fields:
                row[field] = review[field]
        else:
            for field in extra_fields:
                row[field] = ""
    fields = list(rows[0].keys())
    with MASTER.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print({
        "core_total": len(rows),
        "abstract_reviewed": len(reviews),
        "remaining": len(rows) - len(reviews),
        "core_or_secondary": sum(item["decision"].startswith("core_") for item in reviews.values()),
        "excluded": sum(item["decision"].startswith("exclude_") for item in reviews.values()),
    })


if __name__ == "__main__":
    main()
