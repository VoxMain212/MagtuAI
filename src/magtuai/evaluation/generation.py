"""Fixed-context generation experiments, separate from end-to-end search metrics."""

import json
from math import ceil
from pathlib import Path
from statistics import median

from ._io import contracts, digest, dump, jsonl, parse, record, require
from .client import MagtuAIClient, RequestFailure
from .runner import failure, load_metadata, preflight
from .telemetry import ProbeLog, confirmed, payload_digest


def run_generation(input_path: Path, output_dir: Path, *, base_url: str,
                   metadata_path: Path, timeout_seconds: float,
                   telemetry_path: Path | None = None) -> None:
    raw = input_path.read_bytes()
    rows = jsonl(raw)
    spec = contracts()
    validate_input, validate_output, validate_id = (
        spec.validator(name) for name in ("ApiGenerationRequest", "ApiGenerationResponse", "Id"))
    meta = load_metadata(metadata_path, raw, spec)
    seen, seen_payloads = set(), set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"case_id", "question", "context"}:
            raise ValueError("Generation input requires case_id, question and context")
        cid = row["case_id"]
        require(validate_id, cid, "case_id")
        payload = {key: row[key] for key in ("question", "context")}
        require(validate_input, payload, cid)
        items = [item["chunk_id"] for item in payload["context"]]
        size = len(json.dumps(payload["context"], ensure_ascii=False, separators=(",", ":")))
        if cid in seen or len(items) != len(set(items)) or size > spec.defaults["context_max_chars"]:
            raise ValueError(f"{cid}: duplicate ID or context over budget")
        seen.add(cid)
        if telemetry_path is not None:
            key = payload_digest(payload)
            if key in seen_payloads:
                raise ValueError(f"{cid}: duplicate request payload cannot be matched to telemetry")
            seen_payloads.add(key)
    if not seen:
        raise ValueError("Empty generation suite")

    client = MagtuAIClient(base_url, timeout_seconds)
    health = preflight(client, meta, generation=True)
    if telemetry_path is not None and health["mode"] != "ollama":
        raise ValueError("Ollama telemetry requires mode=ollama")
    probe = ProbeLog(telemetry_path) if telemetry_path is not None else None
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "inputs.jsonl").write_bytes(raw)
    dump(output_dir / "run.json", meta)
    dump(output_dir / "health.json", health)
    with (output_dir / "generation.jsonl").open("x", encoding="utf-8") as results, \
         (output_dir / "failures.jsonl").open("x", encoding="utf-8") as failures:
        for row in rows:
            cid = row["case_id"]
            payload = {key: row[key] for key in ("question", "context")}
            try:
                response, elapsed = client.generate(payload)
                try:
                    require(validate_output, response, "ApiGenerationResponse")
                    if response["mode"] != health["mode"]:
                        raise ValueError("API mode changed during run")
                    available = {item["chunk_id"]: item["text"] for item in payload["context"]}
                    if any(item["quote"] not in available.get(item["chunk_id"], "")
                           for item in response["output"]["evidence"]):
                        raise ValueError("Evidence is not a verbatim slice of the supplied context")
                except ValueError as exc:
                    raise RequestFailure("invalid_response", str(exc), status=200, elapsed_ms=elapsed) from exc
                event = probe.evidence(payload, meta["model"]) if probe else None
                if health["mode"] == "fixture":
                    execution = "fixture"
                elif confirmed(event, meta["model"]):
                    execution = "model_confirmed"
                elif not payload["context"] and event is None and response["output"]["status"] == "insufficient":
                    execution = "no_model_empty_context"
                else:
                    execution = "unknown"
                record(results, {"run_id": meta["run_id"], "case_id": cid,
                                 "client_elapsed_ms": elapsed, **response,
                                 "execution": execution, "ollama_telemetry": event})
            except RequestFailure as exc:
                event = probe.evidence(payload, meta["model"]) if probe else None
                problem = failure(meta["run_id"], cid, exc)
                record(failures, {**problem, "ollama_telemetry": event} if event else problem)


def _latency(values):
    values = sorted(values)
    return {"count": len(values), "median_ms": median(values) if values else None,
            "p95_ms": values[ceil(.95 * len(values)) - 1] if values else None}


def _generation_statistics(rows, model):
    categories = {key: [] for key in ("model_confirmed", "no_model_empty_context", "unknown", "fixture")}
    ollama_time = []
    for row in rows:
        if "output" not in row:
            continue
        execution = row.get("execution", "unknown")
        event = row.get("ollama_telemetry")
        if execution not in categories:
            raise ValueError("Unknown execution classification")
        if execution == "model_confirmed" and not confirmed(event, model):
            raise ValueError("Missing or invalid confirmation of model generation")
        categories[execution].append(row["client_elapsed_ms"])
        if execution == "model_confirmed" and isinstance(event.get("total_duration_ns"), int):
            if event["total_duration_ns"] >= 0:
                ollama_time.append(event["total_duration_ns"] / 1_000_000)
    return {key: _latency(values) for key, values in categories.items()}, _latency(ollama_time)


def compare_generation(run_dirs: list[Path]) -> dict:
    """Compare status and exact output on byte-identical input; do not score correctness."""
    if len(run_dirs) < 2:
        raise ValueError("Provide at least two generation runs")
    models, matrix, reference, comparable = [], {}, None, None
    for directory in run_dirs:
        raw = (directory / "inputs.jsonl").read_bytes()
        meta = parse((directory / "run.json").read_bytes())
        health = parse((directory / "health.json").read_bytes())
        if digest(raw) != meta["benchmark_digest"] or (reference is not None and raw != reference):
            raise ValueError("Fixed inputs differ or digest is invalid")
        reference = raw
        settings = (meta["is_synthetic"], health["mode"], meta["prompt_version"], meta["settings"],
                    meta["hardware"], meta["code_commit"], meta["ollama_version"])
        if comparable is not None and comparable != settings:
            raise ValueError("Incompatible modes, prompt, parameters, hardware, runtime or code")
        comparable = settings
        ids = [row["case_id"] for row in jsonl(raw)]
        rows = (jsonl((directory / "generation.jsonl").read_bytes())
                + jsonl((directory / "failures.jsonl").read_bytes()))
        if {row["case_id"] for row in rows} != set(ids) or len(rows) != len(ids):
            raise ValueError("Missing or repeated generation outcome")
        run_id = meta["run_id"]
        if any(model["run_id"] == run_id for model in models):
            raise ValueError("Comparison requires distinct run IDs")
        if any(row["run_id"] != run_id or row.get("mode", health["mode"]) != health["mode"]
               for row in rows):
            raise ValueError("Outcome belongs to a different generation run")
        latency = _latency(row["client_elapsed_ms"] for row in rows if "output" in row)
        by_execution, ollama_time = _generation_statistics(rows, meta["model"])
        models.append({"run_id": run_id, "model": meta["model"], "model_digest": meta["model_digest"],
                       "mode": health["mode"], "is_synthetic": meta["is_synthetic"],
                       "cases": len(ids), "failures": len(ids) - latency["count"],
                       "http_success_median_ms": latency["median_ms"],
                       "http_success_p95_ms": latency["p95_ms"],
                       "client_latency_by_execution": by_execution,
                       "confirmed_ollama_total_latency": ollama_time})
        by_id = {row["case_id"]: row for row in rows}
        for cid in ids:
            row = by_id[cid]
            matrix.setdefault(cid, {})[run_id] = (
                {"output": row["output"], "execution": row["execution"]} if "output" in row
                else {"error_code": row["error_code"]})
    return {"experiment": "fixed_context_generation", "inputs_digest": digest(reference),
            "models": models, "cases": [{"case_id": cid, "outcomes": outcomes,
                                         "different": any(value != next(iter(outcomes.values()))
                                                          for value in outcomes.values())}
                                        for cid, outcomes in matrix.items()]}
