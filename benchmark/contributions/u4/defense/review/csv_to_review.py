"""Validate the independently completed CSV and emit contract Review JSONL."""
import argparse
import csv
import json
from pathlib import Path
from magtuai.evaluation._io import contracts, require

def nullable(v):
    value=v.strip().lower()
    if value=="null":
        return None
    if value=="true":
        return True
    if value=="false":
        return False
    raise ValueError("use true/false/null for review predicates")

def convert(path):
    v=contracts().validator("Review")
    seen=set()
    with path.open(encoding="utf-8-sig",newline="") as stream:
        for i,row in enumerate(csv.DictReader(stream),start=2):
            for k in ("correctness","handling_correct","has_hallucination"):
                row[k]=nullable(row[k])
            for k in ("factual_claims","supported_claims"):
                row[k]=int(row[k])
            require(v,row,f"review CSV line {i}")
            if row["supported_claims"]>row["factual_claims"] or row["has_hallucination"]!=(row["supported_claims"]<row["factual_claims"]):
                raise ValueError(f"inconsistent factual counts at line {i}")
            key=row["run_id"],row["case_id"]
            if key in seen:
                raise ValueError("duplicated review")
            seen.add(key)
            yield row

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    try:
        # Validate all rows before emitting anything.
        for r in list(convert(p.parse_args().input)):
            print(json.dumps(r,ensure_ascii=False))
    except (ValueError,TypeError,KeyError,OSError) as exc:
        p.exit(2,f"review conversion blocked: {exc}\n")
