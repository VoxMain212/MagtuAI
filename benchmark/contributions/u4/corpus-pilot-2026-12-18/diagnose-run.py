"""Cross-check API search traces and identify timed model calls in this pilot."""
from collections import Counter, defaultdict
from math import ceil
import json
from pathlib import Path
from statistics import median

from magtuai.evaluation.telemetry import confirmed, payload_digest

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def jsonl(name):
    return [json.loads(line) for line in (ROOT / name).read_text(encoding="utf-8").splitlines()]


def latency(values):
    values = sorted(values)
    return {"n": len(values), "median_ms": median(values) if values else None,
            "p95_ms": values[ceil(.95 * len(values)) - 1] if values else None}


def main():
    run = read("run/run.json")
    health = read("run/health.json")
    assert health["mode"] == "ollama" and health["answer_source"] == "configured"
    assert health["knowledge_digest"] == run["knowledge_digest"]
    cases = {c["case_id"]: c for c in jsonl("run/cases.jsonl")}
    traces = {x["case_id"]: x["hits"] for x in read("retrieval.json")["cases"]}
    timings = {x["case_id"]: x["client_elapsed_ms"] for x in jsonl("run/timings.jsonl")}
    events = defaultdict(list)
    for row in jsonl("run/telemetry.jsonl"):
        events[row["payload_digest"]].append(row)
    result, totals, seconds, used = [], Counter(), defaultdict(list), set()
    for item in jsonl("run/observations.jsonl"):
        cid = item["case_id"]
        case = cases[cid]
        answer = item["answer"]
        trace = answer["trace"]
        hit_ids = [hit["chunk_id"] for hit in trace["hits"]]
        context_ids = [x["chunk_id"] for x in item["context"]]
        got = list(dict.fromkeys(hit_ids))
        assert got == traces[cid] and len(got) == len(hit_ids), cid
        gold = set(case["relevant_chunk_ids"])
        payload = {"question": case["question"].strip(),
                   "context": [{"chunk_id": x["chunk_id"], "text": x["text"]} for x in item["context"]]}
        key = payload_digest(payload)
        matching = events.get(key, [])
        if len(matching) == 1 and confirmed(matching[0], run["model"]):
            used.add(key)
            bucket = "model_confirmed_failure" if answer["status"] == "unavailable" else "model_confirmed_response"
            seconds[bucket + "_ollama"].append(matching[0]["total_duration_ns"] / 1e6)
        elif not context_ids and not matching and answer["status"] == "insufficient":
            bucket = "no_model_refusal"
        else:
            bucket = "unconfirmed"
        totals[bucket] += 1
        seconds[bucket + "_client"].append(timings[cid])
        result.append({"case_id": cid, "status": answer["status"], "error": trace["error_code"],
                       "method": bucket, "client_ms": timings[cid], "all_top5_in_context": hit_ids == context_ids,
                       "expected_missing_in_search": sorted(gold.difference(hit_ids)),
                       "retrieved_expected_missing_in_context": sorted(gold.intersection(hit_ids).difference(context_ids))})
    failures = jsonl("run/failures.jsonl")
    assert len(result) + len(failures) == len(cases)
    report = {"run_id": run["run_id"], "http_failures": len(failures), "responses": dict(totals),
              "unlinked_model_events": sum(len(values) for key, values in events.items() if key not in used),
              "latency": {key: latency(values) for key, values in seconds.items()}, "observations": result}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
