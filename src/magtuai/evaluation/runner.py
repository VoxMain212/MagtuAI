"""Run a versioned suite against the public API without touching model or retrieval internals."""

from pathlib import Path

from ._io import contracts, digest, dump, jsonl, parse, record, require
from .client import MagtuAIClient, RequestFailure


def load_metadata(metadata_path, raw, spec):
    meta = parse(metadata_path.read_bytes())
    if not isinstance(meta, dict):
        raise ValueError("run metadata must be a JSON object")
    meta["benchmark_digest"] = digest(raw)
    require(spec.validator("Run"), meta, "Run")
    return meta


def preflight(client, meta, *, generation=False):
    health = client.health()
    if not isinstance(health, dict) or health.get("contract_version") != meta["contract_version"]:
        raise ValueError("API contract version does not match Run")
    mode = health.get("mode")
    if mode not in {"fixture", "ollama"}:
        raise ValueError("Unknown API mode")
    if not generation:
        if health.get("answer_configured") is not True:
            raise ValueError("API has no configured /v1/answer backend")
        source = health.get("answer_source")
        valid = (source in {"fixture", "configured"} if meta["is_synthetic"]
                 else mode == "ollama" and source == "configured")
        if not valid or (mode == "fixture" and source != "fixture"):
            raise ValueError("Real RAG requires Ollama and answer_source=configured")
    elif not meta["is_synthetic"] and mode != "ollama":
        raise ValueError("Real isolated generation requires Ollama")
    if mode == "ollama":
        if health.get("model") != meta["model"]:
            raise ValueError("API model tag does not match Run")
        if health.get("prompt_version") != meta["prompt_version"]:
            raise ValueError("API prompt version does not match Run")
        options = health.get("options")
        for remote, local in (("num_ctx", "model_context_tokens"),
                              ("num_predict", "max_output_tokens"), ("temperature", "temperature")):
            if isinstance(options, dict) and remote in options and options[remote] != meta["settings"][local]:
                raise ValueError(f"API option {remote} does not match Run")
    for key in ("knowledge_digest", "model_digest"):
        if health.get(key) is not None and health[key] != meta[key]:
            raise ValueError(f"API {key} does not match Run")
    return health


def failure(run_id, case_id, exc):
    return {"run_id": run_id, "case_id": case_id, "elapsed_ms": exc.elapsed_ms,
            "http_status": exc.status, "error_code": exc.code, "message": str(exc)}


def run_suite(suite_path: Path, output_dir: Path, *, base_url: str,
              metadata_path: Path, timeout_seconds: float) -> None:
    raw = suite_path.read_bytes()
    spec = contracts()
    validate_case, validate_response = (spec.validator(name) for name in ("Case", "ApiAnswerResponse"))
    meta = load_metadata(metadata_path, raw, spec)
    cases = jsonl(raw)
    if not cases:
        raise ValueError("Empty suite")
    ids, splits = set(), {}
    for case in cases:
        require(validate_case, case, "Case")
        cid, family, split = case["case_id"], case["family_id"], case["split"]
        if not case["question"].strip() or cid in ids or splits.setdefault(family, split) != split:
            raise ValueError(f"Blank question, duplicate case_id or split family: {cid}")
        ids.add(cid)
        if case["is_synthetic"] != meta["is_synthetic"]:
            raise ValueError(f"Run and case synthetic flags differ: {cid}")
    client = MagtuAIClient(base_url, timeout_seconds)
    health = preflight(client, meta)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "cases.jsonl").write_bytes(raw)
    dump(output_dir / "run.json", meta)
    dump(output_dir / "health.json", health)
    with (output_dir / "observations.jsonl").open("x", encoding="utf-8") as observations, \
         (output_dir / "failures.jsonl").open("x", encoding="utf-8") as failures, \
         (output_dir / "timings.jsonl").open("x", encoding="utf-8") as timings:
        for case in cases:
            cid = case["case_id"]
            try:
                response, elapsed = client.answer(case["question"])
                try:
                    require(validate_response, response, "ApiAnswerResponse")
                    if response["mode"] != health["mode"]:
                        raise ValueError("API mode changed during run")
                    trace = response["answer"]["trace"]
                    if trace["context_chunk_ids"] != [c["chunk_id"] for c in response["context"]]:
                        raise ValueError("Returned context does not match answer trace")
                except ValueError as exc:
                    raise RequestFailure("invalid_response", str(exc), status=200, elapsed_ms=elapsed) from exc
                if trace["knowledge_digest"] not in (None, meta["knowledge_digest"]):
                    raise RequestFailure("snapshot_mismatch", "Knowledge digest does not match Run",
                                         status=200, elapsed_ms=elapsed)
                ids = {"run_id": meta["run_id"], "case_id": cid}
                record(observations, {**ids, **{k: response[k] for k in
                                               ("answer", "rendered_text", "elapsed_ms", "context")}})
                record(timings, {**ids, "client_elapsed_ms": elapsed})
            except RequestFailure as exc:
                record(failures, failure(meta["run_id"], cid, exc))
