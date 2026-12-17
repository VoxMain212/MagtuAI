"""Summarize manually checked needs against one frozen corpus snapshot."""

import csv
from collections import Counter
from pathlib import Path

from ._io import contracts, require

TOPICS = ("structure", "staff", "navigation", "schedule", "academic_process",
          "documents", "financial_support", "career", "services", "student_life")
FIELDS = ("need_id", "topic", "need", "as_of", "knowledge_digest", "source_locator",
          "verdict", "reviewer")


def score_coverage(path: Path) -> dict:
    checked = []
    ids = set()
    topics = Counter()
    snapshot = None
    spec = contracts()
    validate_date, validate_digest = spec.validator("Date"), spec.validator("Digest")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Invalid coverage CSV header")
        for n, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Invalid columns on row {n}")
            row = {k: v.strip() for k, v in row.items()}
            ident, topic, verdict = row["need_id"], row["topic"], row["verdict"]
            if not ident or ident in ids or topic not in TOPICS or not row["need"]:
                raise ValueError(f"Invalid or duplicate need on row {n}")
            ids.add(ident)
            topics[topic] += 1
            if verdict != "not_checked":
                if verdict not in {"covered", "gap"} or not row["source_locator"] or not row["reviewer"]:
                    raise ValueError(f"Missing evidence or invalid verdict on row {n}")
                current = (row["as_of"], row["knowledge_digest"])
                require(validate_date, current[0], f"coverage row {n}")
                require(validate_digest, current[1], f"coverage row {n}")
                if snapshot is not None and current != snapshot:
                    raise ValueError("Coverage rows mix different corpus snapshots")
                snapshot = current
            checked.append(row)
    if any(topics[topic] != 5 for topic in TOPICS):
        raise ValueError("Expected five needs for each of the ten topics")

    def summarize(rows):
        counts = Counter(row["verdict"] for row in rows)
        covered, total = counts["covered"], counts["covered"] + counts["gap"]
        return {"covered": covered, "gap": counts["gap"], "not_checked": counts["not_checked"],
                "checked": total, "coverage_checked": covered / total if total else None,
                "coverage_final": (covered / total if not counts["not_checked"] else None)}

    return {"as_of": snapshot[0] if snapshot else None,
            "knowledge_digest": snapshot[1] if snapshot else None,
            "overall": summarize(checked),
            "by_topic": {topic: summarize(row for row in checked if row["topic"] == topic)
                         for topic in TOPICS}}
