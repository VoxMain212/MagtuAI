"""Re-score annotated open pilot questions without generation or relabeling."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from magtuai.knowledge import open_retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    rows = []
    with closing(open_retriever(args.index)) as retriever:
        for case in cases:
            gold = set(case["relevant_chunk_ids"])
            if not gold:
                continue
            hits = retriever.search(case["question"], k=5)
            ids = [hit["context"]["chunk"]["chunk_id"] for hit in hits]
            ranks = [rank for rank, chunk in enumerate(ids, 1) if chunk in gold]
            rows.append({
                "case_id": case["case_id"],
                "top_5": ids,
                "matched_ranks": ranks,
                "recall": len(ranks) / len(gold),
                "reciprocal_rank": 1 / ranks[0] if ranks else 0,
            })
        if not rows:
            parser.error("no cases with relevant_chunk_ids")
        print(json.dumps({
            "digest": retriever.knowledge_digest,
            "k": 5,
            "annotated_cases": len(rows),
            "recall_at_5": sum(row["recall"] for row in rows) / len(rows),
            "mrr_at_5": sum(row["reciprocal_rank"] for row in rows) / len(rows),
            "cases_with_a_hit": sum(bool(row["matched_ranks"]) for row in rows),
            "cases_with_first_rank": sum(row["matched_ranks"][:1] == [1] for row in rows),
            "cases_with_all_hits": sum(row["recall"] == 1 for row in rows),
            "results": rows,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
