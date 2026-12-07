"""Validate the v1 integration example and its references."""

import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_fixture():
    root = Path(__file__).resolve().parent
    schema = read_json(root / "schema.v1.json")
    example = read_json(root / "example.v1.json")
    manifest = read_json(root / "manifest.v1.json")

    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(example)
    require(manifest["topics"] == schema["$defs"]["Topic"]["enum"], "Topic lists differ")
    require(
        all(name in schema["$defs"] for name in manifest["schema_definitions"].values()),
        "Manifest refers to an unknown schema definition",
    )

    sources = {source["source_id"]: source for source in example["sources"]}
    chunks = {chunk["chunk_id"]: chunk for chunk in example["chunks"]}
    require(len(sources) == len(example["sources"]), "Duplicate source ID")
    require(len(chunks) == len(example["chunks"]), "Duplicate chunk ID")
    for chunk in chunks.values():
        require(chunk["source_id"] in sources, "Chunk source does not exist")

    case = example["case"]
    run = example["run"]
    observation = example["observation"]
    review = example["review"]
    require(run["contract_version"] == manifest["contract_version"], "Version mismatch")
    require(case["is_synthetic"] and run["is_synthetic"], "Mark the fixture as synthetic")
    require(run["settings"]["k"] == manifest["defaults"]["retrieval_k"], "Inconsistent retrieval k")
    for record in (observation, review):
        require(record["case_id"] == case["case_id"], "Case ID mismatch")
        require(record["run_id"] == run["run_id"], "Run ID mismatch")

    for chunk_id in case["relevant_chunk_ids"]:
        require(chunks[chunk_id]["source_id"] in case["expected_source_ids"], "Unexpected source")
    for source_id in case["expected_source_ids"]:
        require(source_id in sources, "Unknown expected source")

    snapshot = {
        "as_of": run["as_of"],
        "contract_version": run["contract_version"],
        "sources": [sources[key] for key in sorted(sources)],
        "chunks": [chunks[key] for key in sorted(chunks)],
    }
    encoded = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    require(digest == run["knowledge_digest"], "Snapshot digest mismatch")

    answer = observation["answer"]
    trace = answer["trace"]
    require(answer["status"] == case["expected_status"], "Unexpected fixture answer status")
    require(trace["knowledge_digest"] == digest, "Answer refers to another snapshot")
    require(trace["error_code"] is None, "Successful fixture has a technical error")
    hit_ids = [hit["chunk_id"] for hit in trace["hits"]]
    require(len(set(hit_ids)) == len(hit_ids), "Duplicate search hit")
    require(all(chunk_id in chunks for chunk_id in hit_ids), "Unknown search hit")
    require(
        [hit["rank"] for hit in trace["hits"]] == list(range(1, len(hit_ids) + 1)),
        "Search ranks must start at one and be consecutive",
    )

    context_ids = trace["context_chunk_ids"]
    require(context_ids == hit_ids[:len(context_ids)], "Context is not a prefix of search hits")
    require(observation["context"] == [chunks[key] for key in context_ids], "Context differs from snapshot")
    for citation in answer["citations"]:
        source = sources[citation["source_id"]]
        for field in ("title", "url"):
            require(citation[field] == source[field], f"Citation {field} differs from source")
        for evidence in citation["evidence"]:
            chunk_id = evidence["chunk_id"]
            require(chunk_id in context_ids, "Cited chunk was not sent to the model")
            chunk = chunks[chunk_id]
            require(chunk["source_id"] == source["source_id"], "Citation has the wrong source")
            require(evidence["quote"] in chunk["text"], "Quote is absent from the chunk")

    require(review["supported_claims"] <= review["factual_claims"], "Invalid claim counts")
    print("MagtuAI v1: schema, fixture and references valid")


if __name__ == "__main__":
    check_fixture()
