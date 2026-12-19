"""Export blind reviewer material; does not read U4 scores."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from magtuai.evaluation._io import jsonl, parse
from magtuai.knowledge.corpus import load_active

SEED = "u4-defense-blind-v1"
KEYS = ("case_id","question","topic","category","expected_status","criteria","expected_source_ids",
        "relevant_chunk_ids","absence_check")
FIELDS = ("run_id","case_id","reviewer","correctness","handling_correct","factual_claims","supported_claims",
          "has_hallucination","notes")

def index(rr,k):
    out = {v[k]:v for v in rr}
    if len(out)!=len(rr):
        raise ValueError(f"duplicate {k}")
    return out

def packet(a):
    run = a.run
    raw = (run/"cases.jsonl").read_bytes()
    m = parse((run/"run.json").read_bytes())
    if hashlib.sha256(raw).hexdigest()!=m["benchmark_digest"] or m["is_synthetic"]:
        raise ValueError("input digest mismatch or synthetic run")
    c,o,f = [index(rr,"case_id") for rr in (jsonl(raw),jsonl((run/"observations.jsonl").read_bytes()),
                                          jsonl((run/"failures.jsonl").read_bytes()))]
    if not c or (o.keys()&f.keys()) or (o.keys()|f.keys())!=c.keys():
        raise ValueError("incomplete run")
    if any(v["run_id"]!=m["run_id"] for v in [*o.values(),*f.values()]) or any(v["is_synthetic"] for v in c.values()):
        raise ValueError("mixed run or synthetic flag")
    ss,hh,digest = load_active(a.kb,as_of=date.fromisoformat(m["as_of"]))
    if digest!=m["knowledge_digest"]:
        raise ValueError("pinned corpus digest mismatch")
    s,h = index(ss,"source_id"),index(hh,"chunk_id")
    subset = {i for i in c if c[i]["split"]==a.split}
    eligible = {i for i in subset&o.keys() if o[i]["answer"]["status"]!="unavailable" and o[i]["rendered_text"].strip()}
    if not 20<=a.count<=len(eligible):
        raise ValueError(f"{len(eligible)} eligible, need at least {a.count}")
    order=sorted(eligible,key=lambda i:(hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest(),i))
    chosen=[]
    for key in ("category","family_id","case_id"):
        seen={c[i][key] for i in chosen}
        for i in order:
            if i not in chosen and c[i][key] not in seen and len(chosen)<a.count:
                chosen.append(i)
                seen.add(c[i][key])
    out=[dict(record_type="manifest",run_id=m["run_id"],knowledge_digest=digest,
              benchmark_digest=m["benchmark_digest"],split=a.split,seed=SEED,
              rule="category then family coverage, SHA order",reviewable_cases=len(chosen),
              eligible_before_sampling=len(eligible),cases_in_split=len(subset),unreviewable_ids=sorted(subset-eligible),
              categories=dict(Counter(c[i]["category"] for i in chosen)))]
    for i in order:
        if i not in chosen:
            continue
        ca,r=c[i],o[i]
        ans,ctx=r["answer"],r["context"]
        retrieved=[dict(rank=x["rank"],**h[x["chunk_id"]]) for x in ans["trace"]["hits"]]
        if [x["chunk_id"] for x in ctx]!=ans["trace"]["context_chunk_ids"] or any(x!=h[x["chunk_id"]] for x in ctx):
            raise ValueError("observation context differs from pinned evidence or trace")
        ids=set(ca["expected_source_ids"])
        if any(h[x]["source_id"] not in ids for x in ca["relevant_chunk_ids"]):
            raise ValueError("gold/source mismatch")
        ids.update(x["source_id"] for x in [*ctx,*retrieved,*ans["citations"]])
        out.append(dict(record_type="case",run_id=m["run_id"],**{k:ca[k] for k in KEYS},
                        actual_status=ans["status"],actual_answer=r["rendered_text"],citations=ans["citations"],
                        retrieved_chunks=retrieved,context_to_generator=ctx,
                        sources=[{k:s[j][k] for k in ("source_id","title","url")} for j in sorted(ids)]))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest="cmd",required=True)
    q=sp.add_parser("packet")
    q.add_argument("run",type=Path)
    q.add_argument("kb",type=Path)
    q.add_argument("--split",choices=("dev","holdout"),required=True)
    q.add_argument("--count",type=int,default=20)
    q.add_argument("--release")
    sp.add_parser("form").add_argument("packet",type=Path)
    a=p.parse_args()
    try:
        if a.cmd=="form":
            m,*rows=jsonl(a.packet.read_bytes())
            if m["record_type"]!="manifest" or len(rows)!=m["reviewable_cases"]:
                raise ValueError("incomplete packet")
            w=csv.DictWriter(sys.stdout,fieldnames=FIELDS,lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k:r[k] for k in FIELDS[:2]})
        else:
            if a.split=="holdout" and not (a.release or "").strip():
                raise ValueError("missing release reference for internal review of completed private run")
            for v in packet(a):
                print(json.dumps(v,ensure_ascii=False,sort_keys=True))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.exit(2, f"review export blocked: {exc}\n")

if __name__=="__main__":
    main()
