"""Read and validate the versioned knowledge snapshot input."""

from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from typing import cast

from ..contracts import Contracts
from ..types import Chunk, Source

CONTRACT_DIR = Path(__file__).resolve().parents[3] / "contracts"


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _read_records(path: Path, contract: Contracts, schema: str, id_field: str) -> list:
    validator = contract.validator(schema)
    records = []
    seen = set()
    with path.open(encoding="utf-8") as file:
        for line_num, line in enumerate(file, start=1):
            try:
                record = json.loads(line, object_pairs_hook=_unique_members)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_num}: invalid JSON: {exc}") from exc
            error = next(validator.iter_errors(record), None)
            if error is not None:
                field = ".".join(map(str, error.absolute_path)) or "<record>"
                raise ValueError(f"{path.name}:{line_num}: invalid {field}: {error.message}")
            identifier = record[id_field]
            if identifier in seen:
                raise ValueError(f"{path.name}:{line_num}: duplicate {id_field}: {identifier}")
            seen.add(identifier)
            records.append(record)
    return sorted(records, key=lambda row: row[id_field])


def _check_dates(source: Source) -> None:
    def must_precede(first: str | None, second: str | None, fields: str) -> None:
        if first is not None and second is not None and date.fromisoformat(first) > date.fromisoformat(second):
            raise ValueError(f"{source['source_id']}: invalid date order: {fields}")

    must_precede(source["effective_from"], source["effective_until"], "effective_from ≤ effective_until")
    must_precede(source["checked_on"], source["review_by"], "checked_on ≤ review_by")
    must_precede(source["published_on"], source["updated_on"], "published_on ≤ updated_on")
    must_precede(source["published_on"], source["checked_on"], "published_on ≤ checked_on")
    must_precede(source["updated_on"], source["checked_on"], "updated_on ≤ checked_on")


def _is_active(source: Source, as_of: date) -> bool:
    start, end = source["effective_from"], source["effective_until"]
    return (
        source["state"] == "active"
        and date.fromisoformat(source["checked_on"]) <= as_of <= date.fromisoformat(source["review_by"])
        and (start is None or date.fromisoformat(start) <= as_of)
        and (end is None or date.fromisoformat(end) >= as_of)
    )


def load_active(kb_dir: Path, *, as_of: date) -> tuple[list[Source], list[Chunk], str]:
    """Validate every input record before selecting the reproducible active slice."""
    if type(as_of) is not date:
        raise ValueError("as_of must be a date")
    contract = Contracts(CONTRACT_DIR)
    sources = cast(list[Source], _read_records(kb_dir / "sources.jsonl", contract, "Source", "source_id"))
    chunks = cast(list[Chunk], _read_records(kb_dir / "chunks.jsonl", contract, "Chunk", "chunk_id"))
    all_ids = {row["source_id"] for row in sources}
    for source in sources:
        _check_dates(source)
    for chunk in chunks:
        if chunk["source_id"] not in all_ids:
            raise ValueError(f"{chunk['chunk_id']}: unknown source_id: {chunk['source_id']}")

    active_sources = [row for row in sources if _is_active(row, as_of)]
    active_ids = {row["source_id"] for row in active_sources}
    active_chunks = [row for row in chunks if row["source_id"] in active_ids]
    digest_input = {
        "as_of": as_of.isoformat(), "contract_version": contract.version,
        "sources": active_sources, "chunks": active_chunks,
    }
    digest = sha256(canonical_json(digest_input).encode("utf-8")).hexdigest()
    return active_sources, active_chunks, digest
