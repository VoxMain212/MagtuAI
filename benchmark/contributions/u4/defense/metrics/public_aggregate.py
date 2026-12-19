"""Publish only aggregate holdout outcomes, never questions, answers or judgments."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from magtuai.evaluation._io import jsonl, parse
from score import score

def aggregate(run, reviews, grades, performance):
    results = score(run,reviews,grades)
    cs = jsonl((run/"cases.jsonl").read_bytes())
    if not cs or any(x["split"]!="holdout" or x["is_synthetic"] for x in cs):
        raise ValueError("use the single frozen real holdout partition")
    o={r["case_id"]:r for r in jsonl((run/"observations.jsonl").read_bytes())}
    rev={r["case_id"]:r for r in jsonl(reviews.read_bytes())}
    all_cases=results["overall"]
    if all_cases["review_coverage"]["value"]!=1 or all_cases["scenario_success"]["value"] is None:
        raise ValueError("do not publish incomplete substantive assessments")
    err=Counter()
    profiles={}
    for c in cs:
        i,want=c["case_id"],c["expected_status"]
        prof=profiles.setdefault(c["category"],Counter())
        prof["total"]+=1
        if i not in o or o[i]["answer"]["status"]=="unavailable":
            err["technical"]+=1
            prof["technical"]+=1
            continue
        r,t=rev[i],o[i]["answer"]
        exact=want==t["status"] and (r["correctness"] if want=="answered" else r["handling_correct"])
        prof["actual_"+t["status"]]+=1
        prof["hallucination"]+=r["has_hallucination"]
        if exact and not r["has_hallucination"]:
            prof["pass"]+=1
            continue
        if want=="answered":
            g=set(c["relevant_chunk_ids"])
            hits={h["chunk_id"] for h in t["trace"]["hits"] if h["rank"]<=5}
            ctx=set(t["trace"]["context_chunk_ids"])
            if not g<=hits:
                err["retrieval_missing_annotated"]+=1
            elif not g<=ctx:
                err["context_missing_annotated"]+=1
            else:
                err["generation_or_rubric_with_full_context"]+=1
        else:
            err["nonanswer_action_or_unsupported_claim"]+=1
    assert sum(err.values()) == len(cs)-all_cases["scenario_success"]["numerator"]
    public = {k:v for k,v in all_cases.items() if not k.endswith("case_ids")}
    if "partly_correct_answers" in public:
        public["partly_correct_answers"]={k:v for k,v in public["partly_correct_answers"].items() if k!="unclassified_case_ids"}
    p=parse(performance.read_bytes())
    if p["attempts"]!=len(cs):
        raise ValueError("performance and quality counts differ")
    safe_perf={k:v for k,v in p.items() if k not in {"requests","first_model"}}
    if p["first_model"]:
        safe_perf["first_confirmed_model"]={k:v for k,v in p["first_model"].items() if k!="case_id"}
    SH=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    raw={name:SH(run/name) for name in ("cases.jsonl","observations.jsonl","failures.jsonl","timings.jsonl","run.json","health.json")}
    contexts=[r["context"] for r in o.values()]
    lengths=[sum(len(c["text"]) for c in ctx) for ctx in contexts]
    context_size={"traced_observations":len(contexts),
                  "empty":sum(not ctx for ctx in contexts),
                  "chunk_count_max":max(map(len,contexts),default=0),
                  "text_chars_min":min(lengths,default=None),
                  "text_chars_median":median(lengths) if lengths else None,
                  "text_chars_max":max(lengths,default=None)}
    return dict(run_id=results["run_id"],benchmark_digest=results["benchmark_digest"],
                manifest=parse((run/"run.json").read_bytes()),
                paired_human_review="pending; no results represented here",
                scope="untuned frozen holdout, human-independent review not yet performed; U4 AI-assisted scoring",
                raw_sha256=raw, overall=public, failed_case_primary_diagnoses=dict(sorted(err.items())),
                by_category={k:dict(sorted(v.items())) for k,v in sorted(profiles.items())},
                context_size=context_size, performance=safe_perf)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--reviews",type=Path,required=True)
    p.add_argument("--grades",type=Path,required=True)
    p.add_argument("--performance",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(aggregate(a.run,a.reviews,a.grades,a.performance),ensure_ascii=False,indent=2))
