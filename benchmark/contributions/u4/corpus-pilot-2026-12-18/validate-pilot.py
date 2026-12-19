"""Check the frozen pilot inputs and evidence against the local U2 index."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from magtuai.evaluation._io import contracts

ROOT = Path(__file__).resolve().parent
DIGEST = "b8d2230d4b89431e61a453e3b63b8adc92c8739976694335dafe503e361af2de"
INPUTS_SHA256 = "836dc95fe8e1edbaf1185ccbae9d25ef081ab735dac4cb7bf5eaa013a616c36f"


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check(index):
    with sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True) as db:
        meta = dict(db.execute("SELECT key, value FROM metadata"))
        assert meta["as_of"] == "2026-12-18" and meta["knowledge_digest"] == DIGEST
        active = {chunk_id: json.loads(record) for chunk_id, record in db.execute(
            "SELECT chunks.chunk_id, chunks.record FROM chunks JOIN entries USING (chunk_id)"
        )}
    assert len(active) == 248
    assert sha256((ROOT / "cases.jsonl").read_bytes()).hexdigest() == INPUTS_SHA256
    cases = jsonl(ROOT / "cases.jsonl")
    assert len(cases) == len({row["case_id"] for row in cases}) == 28
    assert len({row["topic"] for row in cases if row["topic"]}) == 10
    validator = contracts().validator("Case")
    for row in cases:
        validator.validate(row)
        assert row["split"] == "dev" and row["is_synthetic"] is False
        assert {active[key]["source_id"] for key in row["relevant_chunk_ids"]} == set(row["expected_source_ids"])
    original = jsonl(ROOT.parent / "draft-candidates.jsonl")
    bindings = jsonl(ROOT / "draft-bindings.jsonl")
    assert [row["draft_id"] for row in bindings] == [row["draft_id"] for row in original]
    for row in bindings:
        for pointer in row["possible_evidence"]:
            c = active[pointer["chunk_id"]]
            assert pointer["source_id"] == c["source_id"] and pointer["locator"] == c["locator"]
    def read_csv(path):
        with path.open(encoding="utf-8", newline="") as src:
            return list(csv.DictReader(src))
    checklist = read_csv(ROOT.parent / "coverage-checklist.csv")
    checked = read_csv(ROOT / "coverage.csv")
    ident = lambda row: (row["need_id"], row["topic"], row["need"])
    assert [ident(r) for r in checked] == [ident(r) for r in checklist]
    coverage = Counter()
    for row in checked:
        state, _, evidence = row["source_locator"].partition(": ")
        assert row["knowledge_digest"] == DIGEST and row["as_of"] == meta["as_of"]
        assert row["verdict"] == {"covered": "covered", "partial": "gap", "absent": "gap"}[state]
        ids = re.findall(r"u2_[a-z0-9_]+", evidence.split(" — ", 1)[0])
        assert ids and all(key in active for key in ids)
        coverage[state] += 1
    assert coverage == {"covered": 22, "partial": 22, "absent": 6}
    return cases, bindings, checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    args = parser.parse_args()
    cases, bindings, checked = check(args.index)
    print(f"{len(cases)} open cases, {len(bindings)} draft bindings, {len(checked)} checked needs")
