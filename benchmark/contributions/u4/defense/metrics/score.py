"""Contract-checked score + explicit, separately recorded incomplete answers."""
import argparse
import csv
import json
from pathlib import Path
from magtuai.evaluation._io import jsonl
from magtuai.evaluation.metrics import score_run

def score(run, reviews, grades):
    out = score_run(run, reviews)
    c = {r["case_id"]: r for r in jsonl((run / "cases.jsonl").read_bytes())}
    o = {r["case_id"]: r["answer"]["status"] for r in jsonl((run / "observations.jsonl").read_bytes())}
    r = {r["case_id"]: r for r in jsonl(reviews.read_bytes())}
    classified = {}
    if grades:
        with grades.open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream)
            if set(rows.fieldnames or ()) != {"run_id", "case_id", "grade", "why"}:
                raise ValueError("invalid grade CSV header")
            for row in rows:
                i = row["case_id"]
                if (row["run_id"] != out["run_id"] or i in classified or i not in c
                        or c[i]["expected_status"] != "answered" or o.get(i) != "answered"
                        or i not in r or r[i]["correctness"] is not False
                        or row["grade"] not in {"partial", "incorrect"} or not row["why"].strip()
                        or row["grade"] == "partial" and not r[i]["supported_claims"]):
                    raise ValueError("invalid partial/incorrect judgment")
                classified[i] = row["grade"]
    for k in ("overall", "by_split"):
        groups = [("all", out[k])] if k == "overall" else out[k].items()
        for split, stage in groups:
            positives = [i for i in c if c[i]["expected_status"] == "answered"
                         and split in {"all", c[i]["split"]}]
            answered = [i for i in positives if o.get(i) == "answered"]
            missing = [i for i in answered if r.get(i, {}).get("correctness") is None
                       or (r[i]["correctness"] is False and i not in classified)]
            partial = sum(classified.get(i) == "partial" for i in answered)
            stage["fully_correct_answers"] = stage["correctness"]
            stage["partly_correct_answers"] = {"numerator": partial, "denominator": len(positives),
                                               "value": partial/len(positives) if positives and not missing else None,
                                               "unclassified_case_ids": missing}
    return out

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("reviews", type=Path)
    p.add_argument("--grades", type=Path)
    p.add_argument("--overall-only", action="store_true")
    a = p.parse_args()
    result = score(a.run, a.reviews, a.grades)
    if a.overall_only:
        result = {k:result[k] for k in ("run_id", "is_synthetic", "benchmark_digest", "overall")}
    print(json.dumps(result, ensure_ascii=False, indent=2))
