"""Recompute paired open-pilot metrics from the same frozen inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from magtuai.evaluation.metrics import score_run

FIELDS = ("recall_at_5", "mrr_at_5", "context_recall", "correctness", "faithfulness",
          "hallucinations", "hallucinations_without_sufficient_answer", "false_refusals",
          "correct_non_answer_handling", "technical_failure_rate", "scenario_success")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def idx(path):
    return {r["case_id"]: r for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() for r in [json.loads(line)]}


def ratio(n, d):
    return {"numerator": n, "denominator": d, "value": n / d if d else None}


def extract(run, reviews, suite):
    s = score_run(run, reviews)["overall"]
    obs, fail, jud = (idx(p) for p in (run/"observations.jsonl", run/"failures.jsonl", reviews))
    metrics = {k: s[k] for k in FIELDS}
    metrics["handling_by_expected_status"] = s["handling_by_expected_status"]
    metrics["technical_success"] = ratio(s["cases"] - s["technical_failure_rate"]["numerator"], s["cases"])
    metrics["statuses"] = s["status_counts"]
    cases, h, n = {}, 0, 0
    for cid, c in suite.items():
        a = obs[cid]["answer"] if cid in obs else None
        status = a["status"] if a else "transport_or_protocol_failure"
        trace = a["trace"] if a else {}
        err = trace.get("error_code") if a else fail[cid]["error_code"]
        ids = {x["chunk_id"] for x in trace.get("hits", []) if x["rank"] <= 5}
        gold = set(c["relevant_chunk_ids"])
        if c["expected_status"] == "answered":
            n += 1
            h += bool(ids & gold)
        if status not in {"unavailable", "transport_or_protocol_failure"} and cid not in jud:
            raise ValueError(f"{cid}: missing content review")
        r = jud.get(cid, {})
        ok = (status == c["expected_status"] and not r.get("has_hallucination", False)
              and bool(r.get("correctness") if status == "answered" else r.get("handling_correct")))
        cases[cid] = dict(status=status, error=err, accepted=ok)
    metrics["hit_rate_at_5"] = ratio(h, n)
    assert sum(c["accepted"] for c in cases.values()) == s["scenario_success"]["numerator"]
    return metrics, cases


def compare(a, ar, b, br):
    sa, sb = (r/"cases.jsonl" for r in (a, b))
    if sa.read_bytes() != sb.read_bytes():
        raise ValueError("the two frozen suites must be byte-identical")
    ma, mb = (read(r/"run.json") for r in (a, b))
    for k in ("as_of", "knowledge_digest", "benchmark_digest", "model", "model_digest", "ollama_version", "settings"):
        if ma[k] != mb[k]:
            raise ValueError(f"not paired: {k} differs")
    assert hashlib_fixed_digest(sa, ma)
    inputs = idx(sa)
    x, ax = extract(a, ar, inputs)
    y, bx = extract(b, br, inputs)
    rows = {cid: dict(expected=c["expected_status"], before=ax[cid], after=bx[cid])
            for cid, c in inputs.items()}
    improvements = [cid for cid, r in rows.items() if not r["before"]["accepted"] and r["after"]["accepted"]]
    regressions = [cid for cid, r in rows.items() if r["before"]["accepted"] and not r["after"]["accepted"]]
    return dict(cases=len(inputs), digest=ma["knowledge_digest"], benchmark_digest=ma["benchmark_digest"],
                before_run=ma["run_id"], after_run=mb["run_id"], before=x, after=y,
                improvements=improvements, regressions=regressions, pairs=rows)


def hashlib_fixed_digest(path, metadata):
    return sha256(path.read_bytes()).hexdigest() == metadata["benchmark_digest"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("before_run", "before_reviews", "after_run", "after_reviews"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(compare(a.before_run, a.before_reviews, a.after_run, a.after_reviews),
                     ensure_ascii=False, indent=2))
