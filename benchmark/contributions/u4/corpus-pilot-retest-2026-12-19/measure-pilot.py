"""Summarize separate cold, warm, program-only and failed timing buckets."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv,json,math,sys
from magtuai.evaluation.telemetry import confirmed,payload_digest

p=Path(sys.argv[1])
def read(name):return json.loads((p/name).read_text())
def rows(name):return [json.loads(x) for x in (p/name).read_text().splitlines() if x.strip()]
def stats(x):
    x=sorted(x)
    return dict(n=len(x),median=median(x) if x else None,p95=x[math.ceil(.95*len(x))-1] if x else None)
cases={r["case_id"]:r for r in rows("run/cases.jsonl")}
timings={r["case_id"]:r["client_elapsed_ms"] for r in rows("run/timings.jsonl")}
events=defaultdict(list)
for event in rows("run/telemetry.jsonl"):
    events[event["payload_digest"]].append(event)
tag=read("run/run.json")["model"]
linked=set()
first=None
buckets=defaultdict(list)
records=[]
for obs in rows("run/observations.jsonl"):
    case=cases[obs["case_id"]]
    ans=obs["answer"]; ctx=obs["context"]
    payload=dict(question=case["question"].strip(),context=[dict(chunk_id=x["chunk_id"],text=x["text"]) for x in ctx])
    dig=payload_digest(payload); q=events.get(dig,[]); elapsed=timings[obs["case_id"]]
    if len(q)==1 and confirmed(q[0],tag):
        if dig in linked:
            raise ValueError("ambiguous times")
        linked.add(dig)
        event=q[0]
        if first is None:
            first=dict(case_id=obs["case_id"],client_ms=elapsed,status=ans["status"],
                       ollama_load_ms=event["load_duration_ns"]/1e6)
        name="model_failure" if ans["status"]=="unavailable" else "model_response"
        if obs["case_id"] != first["case_id"]:
            buckets["warm_"+name].append(elapsed)
    elif not ctx and not q and ans["status"] in {"insufficient","clarify"}:
        name="program_"+ans["status"]
    else:
        name="unconfirmed"
    buckets[name].append(elapsed)
    records.append(dict(case_id=obs["case_id"],status=ans["status"],bucket=name,client_ms=elapsed))
failures=rows("run/failures.jsonl")
if len(records)+len(failures)!=len(cases):
    raise ValueError("run incomplete")
groups=defaultdict(list)
with (p/"ram.csv").open(newline="",encoding="utf-8") as f:
    for row in csv.DictReader(f):
        groups[row["phase"]].append(row)
ram={}
for phase, all_rows in groups.items():
    rows_ok=[r for r in all_rows if r["pss_kib"] and r["rss_kib"]]
    if not rows_ok:
        raise ValueError(f"{phase}: no valid RAM samples")
    max_n=max(int(r["process_count"]) for r in rows_ok)
    if phase in ("workload","idle_loaded") and max_n<4:
        raise ValueError(f"{phase}: missing runner")
    ram[phase]=dict(samples=len(all_rows),valid=len(rows_ok),max_process_count=max_n,
                    peak_pss_kib=max(int(r["pss_kib"]) for r in rows_ok),
                    median_pss_kib=median(int(r["pss_kib"]) for r in rows_ok),
                    peak_rss_kib=max(int(r["rss_kib"]) for r in rows_ok))
print(json.dumps(dict(first_model_request=first,client_ms={name:stats(values) for name,values in buckets.items()},
                      unlinked_events=sum(len(v) for k,v in events.items() if k not in linked),
                      transport_failures=len(failures),ram=ram,case_timings=records),ensure_ascii=False,indent=2))
