"""Convert human/AI-assisted judgments to Reviews without deciding any case."""
import argparse
import csv
import json
from pathlib import Path
from magtuai.evaluation._io import jsonl, parse

def export(run, files, reviewer, dest):
    run_id = parse((run/"run.json").read_bytes())["run_id"]
    cases = {r["case_id"]:r for r in jsonl((run/"cases.jsonl").read_bytes())}
    observations = {r["case_id"]:r for r in jsonl((run/"observations.jsonl").read_bytes())}
    failures = {r["case_id"] for r in jsonl((run/"failures.jsonl").read_bytes())}
    if set(cases) != set(observations)|failures or set(observations)&failures:
        raise ValueError("the run is not complete")
    eligible = {i for i in observations if observations[i]["answer"]["status"]!="unavailable"}
    ratings, grades = {}, []
    for path in files:
        with path.open(encoding="utf-8",newline="") as stream:
            for i,g,n,m,why in csv.reader(stream,delimiter="\t"):
                if i not in eligible or i in ratings or not why.strip() or not 0 <= int(m) <= int(n):
                    raise ValueError("missing, duplicate, technical or malformed review")
                o = observations[i]["answer"]["status"]
                want = cases[i]["expected_status"]
                grade_allowed = {"full","partial","incorrect"} if want=="answered" else {"handle","incorrect"}
                if g not in grade_allowed or (g in {"full","handle"} and want!=o):
                    raise ValueError("grade inconsistent with the status or taxonomy")
                if g=="partial" and (o!="answered" or not int(m)):
                    raise ValueError("partial must contain a supported element in an answered case")
                ratings[i] = dict(run_id=run_id,case_id=i,reviewer=reviewer,correctness=(g=="full") if want=="answered" else None,
                                 handling_correct=g in {"full","handle"},factual_claims=int(n),supported_claims=int(m),
                                 has_hallucination=int(n)>int(m),notes=why)
                if want==o=="answered" and g in {"partial","incorrect"}:
                    grades.append((run_id,i,g,why))
    if eligible != ratings.keys():
        raise ValueError(f"{len(eligible-ratings.keys())} reviewable cases missing")
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"reviews.jsonl").write_text("".join(json.dumps(ratings[i],ensure_ascii=False)+"\n" for i in cases if i in ratings),encoding="utf-8")
    with (dest/"grades.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n");writer.writerow(("run_id","case_id","grade","why"));writer.writerows(grades)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--input-tsv",action="append",type=Path,required=True)
    p.add_argument("--reviewer",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    export(a.run,a.input_tsv,a.reviewer,a.out)
