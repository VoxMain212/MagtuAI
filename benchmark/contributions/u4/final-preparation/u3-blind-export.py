"""Export only reviewable open pilot results and frozen criteria; never read U4 scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

SEED = "u3-open-2026-12-19-v1"
CASE_KEYS = ("case_id", "question", "topic", "category", "expected_status", "criteria",
             "expected_source_ids", "relevant_chunk_ids", "absence_check")


def unique(p, name):
    out = {}
    for line in (p / name).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["case_id"] in out:
                raise ValueError(f"duplicate case in {name}")
            out[row["case_id"]] = row
    return out


def packet(p):
    meta = json.loads((p / "run.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((p / "cases.jsonl").read_bytes()).hexdigest()
    if meta["benchmark_digest"] != digest or meta["is_synthetic"]:
        raise ValueError("unexpected input digest or synthetic run")
    cases, observations, failures = (unique(p, n) for n in
                                     ("cases.jsonl", "observations.jsonl", "failures.jsonl"))
    if not cases or set(observations) & set(failures) or set(observations) | set(failures) != set(cases):
        raise ValueError("incomplete input/output match")
    if any(x["run_id"] != meta["run_id"] for x in [*observations.values(), *failures.values()]):
        raise ValueError("inconsistent run_id")
    if any(c["split"] != "dev" or c["is_synthetic"] for c in cases.values()):
        raise ValueError("only non-synthetic open dev allowed")
    ids = [cid for cid, o in observations.items() if o["answer"]["status"] != "unavailable"
           and o["rendered_text"].strip()]
    if len(ids) < 20:
        raise ValueError(f"only {len(ids)} reviewable cases; need 20")
    ids.sort(key=lambda i: (hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest(), i))
    yield dict(record_type="manifest", run_id=meta["run_id"], knowledge_digest=meta["knowledge_digest"],
               benchmark_digest=digest, seed=SEED, rule="all reviewable open cases in deterministic order",
               reviewable_cases=len(ids), total_cases=len(cases), excluded_ids=sorted(set(cases) - set(ids)),
               categories=dict(Counter(cases[k]["category"] for k in ids)))
    for cid in ids:
        o = observations[cid]
        answer = o["answer"]
        yield dict(record_type="case", run_id=meta["run_id"], **{f: cases[cid][f] for f in CASE_KEYS},
                   actual_status=answer["status"], actual_answer=o["rendered_text"],
                   citations=answer["citations"], context=[{f: c[f] for f in
                   ("chunk_id", "source_id", "section", "locator", "text")} for c in o["context"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    for row in packet(parser.parse_args().run):
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
