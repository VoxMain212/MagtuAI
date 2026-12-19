"""Score an immutable end-to-end benchmark run with adjudicated manual reviews."""

from collections import Counter
import math
from pathlib import Path
from statistics import median

from ._io import contracts, digest, parse, require
from .trace import validate_answer_trace


def _decode(raw, location, validator):
    try:
        record = parse(raw)
    except ValueError as exc:
        raise ValueError(f"{location}: {exc}") from exc
    require(validator, record, location)
    return record


def _rows(raw, path, validator):
    return [
        _decode(line, f"{path}:{index}", validator)
        for index, line in enumerate(raw.decode("utf-8").split("\n"), 1)
        if line.strip()
    ]


def _index(rows, path):
    result = {}
    for row in rows:
        key = row["case_id"]
        if key in result:
            raise ValueError(f"{path}: duplicate case_id {key}")
        result[key] = row
    return result


def _ratio(n, d, *, complete=True):
    return {"numerator": n, "denominator": d, "value": n / d if d and complete else None}


def _summarize(cases, observations, failures, reviews):
    counters = Counter()
    statuses = Counter()
    technical_codes = Counter()
    needs_review = []
    latencies = []
    refusal_groups = {status: Counter() for status in ("insufficient", "clarify", "conflict")}

    for case in cases:
        key = case["case_id"]
        expected = case["expected_status"]
        sufficient = expected == "answered"
        counters["sufficient"] += sufficient
        counters["non_answer"] += not sufficient

        observation = observations.get(key)
        failure = failures.get(key)
        review = reviews.get(key)
        status = observation["answer"]["status"] if observation else "transport_or_protocol_failure"
        statuses[status] += 1
        technical = failure is not None or status == "unavailable"
        counters["technical"] += technical
        trace = observation["answer"]["trace"] if observation else {}
        if technical:
            code = failure["error_code"] if failure else trace["error_code"] or "unavailable"
            technical_codes[code] += 1
        else:
            counters["reviewable"] += 1
            counters["reviewed"] += review is not None
            if review is None:
                needs_review.append(key)
            latencies.append(observation["elapsed_ms"])

        if sufficient:
            relevant = set(case["relevant_chunk_ids"])
            first_hits = [hit for hit in trace.get("hits", []) if hit["rank"] <= 5]
            matched = [hit for hit in first_hits if hit["chunk_id"] in relevant]
            counters["hits"] += bool(matched)
            counters["recall"] += len({hit["chunk_id"] for hit in matched}) / len(relevant)
            counters["mrr"] += 1 / min(hit["rank"] for hit in matched) if matched else 0
            context_hits = set(trace.get("context_chunk_ids", [])) & relevant
            counters["context_recall"] += len(context_hits) / len(relevant)
            if case["category"] == "multi_evidence":
                counters["multi"] += 1
                counters["multi_all_annotated_in_search"] += {hit["chunk_id"] for hit in matched} == relevant
                counters["multi_all_annotated"] += context_hits == relevant
            if status == "answered":
                if review is None or review["correctness"] is None:
                    counters["unknown_correctness"] += 1
                elif review["correctness"]:
                    counters["correct"] += 1
                    counters["successful"] += not review["has_hallucination"]
            counters["false_refusals"] += status in refusal_groups
        else:
            group = refusal_groups[expected]
            group["eligible"] += 1
            if expected == "insufficient" and not technical:
                group["unreviewed_hallucination"] += review is None
                group["hallucinated"] += bool(review and review["has_hallucination"])
            if status == expected:
                group["unknown"] += review is None
                if review is not None and review["handling_correct"]:
                    group["correct"] += 1
                    counters["handling_correct"] += 1
                    counters["successful"] += not review["has_hallucination"]
                if review is None:
                    counters["unknown_handling"] += 1
            if not technical and review is None:
                counters["unknown_non_answer_hallucination"] += 1

        # A technical failure did not produce factual claims; don't turn it into a refusal.
        if review is not None and not technical:
            factual, supported = review["factual_claims"], review["supported_claims"]
            counters["claims"] += factual
            counters["supported"] += supported
            counters["responses_with_claims"] += factual > 0
            counters["all_claims_supported"] += factual > 0 and factual == supported
            counters["hallucinations"] += review["has_hallucination"]
            counters["non_answer_hallucinations"] += not sufficient and review["has_hallucination"]

    c = counters
    complete_review = c["reviewable"] == c["reviewed"]
    latency = sorted(latencies)
    return {
        "cases": len(cases),
        "status_counts": dict(sorted(statuses.items())),
        "technical_error_counts": dict(sorted(technical_codes.items())),
        "review_coverage": _ratio(c["reviewed"], c["reviewable"]),
        "missing_review_case_ids": needs_review,
        "recall_at_5": _ratio(c["recall"], c["sufficient"]),
        "hit_rate_at_5": _ratio(c["hits"], c["sufficient"]),
        "multi_evidence_all_annotated_in_search_at_5": _ratio(c["multi_all_annotated_in_search"], c["multi"]),
        "mrr_at_5": _ratio(c["mrr"], c["sufficient"]),
        "context_recall": _ratio(c["context_recall"], c["sufficient"]),
        "multi_evidence_all_annotated_in_context": _ratio(c["multi_all_annotated"], c["multi"]),
        "correctness": _ratio(c["correct"], c["sufficient"], complete=not c["unknown_correctness"]),
        "false_refusals": _ratio(c["false_refusals"], c["sufficient"]),
        "faithfulness": _ratio(c["supported"], c["claims"]),
        "all_claims_supported": _ratio(c["all_claims_supported"], c["responses_with_claims"]),
        "hallucinations": _ratio(c["hallucinations"], len(cases), complete=complete_review),
        "hallucinations_without_sufficient_answer": _ratio(
            c["non_answer_hallucinations"], c["non_answer"],
            complete=not c["unknown_non_answer_hallucination"],
        ),
        "correct_non_answer_handling": _ratio(
            c["handling_correct"], c["non_answer"], complete=not c["unknown_handling"],
        ),
        "handling_by_expected_status": {
            status: _ratio(group["correct"], group["eligible"], complete=not group["unknown"])
            for status, group in refusal_groups.items()
        },
        "unsupported_claims_when_information_missing": _ratio(
            refusal_groups["insufficient"]["hallucinated"], refusal_groups["insufficient"]["eligible"],
            complete=not refusal_groups["insufficient"]["unreviewed_hallucination"],
        ),
        "technical_success_rate": _ratio(len(cases)-c["technical"], len(cases)),
        "technical_failure_rate": _ratio(c["technical"], len(cases)),
        "scenario_success": _ratio(
            c["successful"], len(cases), complete=not (c["unknown_correctness"] or c["unknown_handling"]),
        ),
        "nontechnical_server_latency_ms": {
            "count": len(latency),
            "median": median(latency) if latency else None,
            "p95": latency[math.ceil(0.95 * len(latency)) - 1] if latency else None,
        },
    }


def score_run(run_dir: Path, reviews_path: Path) -> dict[str, object]:
    """Score saved outcomes against the exact saved suite and one final review per case.

    Ratios expose their numerator and denominator. Zero denominators or incomplete
    full-suite human judgments have no value. Claim-level metrics describe reviewed
    claims only; see review_coverage for completeness. p95 uses the nearest rank.
    """
    contract = contracts()
    run_path = run_dir / "run.json"
    run = _decode(run_path.read_bytes(), run_path, contract.validator("Run"))
    cases_path = run_dir / "cases.jsonl"
    suite = cases_path.read_bytes()
    if digest(suite) != run["benchmark_digest"]:
        raise ValueError("cases.jsonl: benchmark digest mismatch")
    cases = _index(_rows(suite, cases_path, contract.validator("Case")), cases_path)
    if not cases:
        raise ValueError("cases.jsonl: empty suite")

    def read_rows(path, definition):
        rows = _index(_rows(path.read_bytes(), path, contract.validator(definition)), path)
        for key, row in rows.items():
            if row["run_id"] != run["run_id"] or key not in cases:
                raise ValueError(f"{path}: unexpected run_id or case_id for {key}")
        return rows

    splits = {}
    for key, case in cases.items():
        family, split = case["family_id"], case["split"]
        if splits.setdefault(family, split) != split:
            raise ValueError(f"cases.jsonl: family {family} crosses dev and holdout")
        if case["is_synthetic"] != run["is_synthetic"]:
            raise ValueError(f"cases.jsonl: synthetic flag mismatch for {key}")

    observations = read_rows(run_dir / "observations.jsonl", "Observation")
    failures = read_rows(run_dir / "failures.jsonl", "Failure")
    if (observations.keys() & failures.keys()
            or (observations.keys() | failures.keys()) != cases.keys()):
        raise ValueError("run coverage: every case must have exactly one observation or failure")
    for key, row in observations.items():
        try:
            validate_answer_trace(row["answer"], row["context"], run["knowledge_digest"])
        except ValueError as exc:
            raise ValueError(f"observations.jsonl: {exc} for {key}") from exc
    reviews = read_rows(reviews_path, "Review")
    for key, review in reviews.items():
        if review["supported_claims"] > review["factual_claims"]:
            raise ValueError(f"{reviews_path}: supported claims exceed factual claims for {key}")
        unsupported = review["supported_claims"] < review["factual_claims"]
        if review["has_hallucination"] != unsupported:
            raise ValueError(f"{reviews_path}: has_hallucination disagrees with unsupported claims for {key}")

    def summarize(subset):
        return _summarize(list(subset), observations, failures, reviews)

    topics = sorted({case["topic"] for case in cases.values() if case["topic"] is not None})
    if any(case["topic"] is None for case in cases.values()):
        topics.append(None)
    by_topic = {}
    holdout_by_topic = {}
    for topic in topics:
        matching = [case for case in cases.values() if case["topic"] == topic]
        by_topic[topic or "no_topic"] = summarize(matching)
        holdout_by_topic[topic or "no_topic"] = summarize(
            case for case in matching if case["split"] == "holdout"
        )
    return {
        "run_id": run["run_id"],
        "is_synthetic": run["is_synthetic"],
        "benchmark_digest": run["benchmark_digest"],
        "overall": summarize(cases.values()),
        "by_split": {
            split: summarize(case for case in cases.values() if case["split"] == split)
            for split in ("dev", "holdout")
        },
        "by_topic": by_topic,
        "holdout_by_topic": holdout_by_topic,
    }
