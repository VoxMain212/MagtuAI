"""Report or verify the public knowledge snapshot, independent of any benchmark."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import date
import json
from pathlib import Path

from magtuai.application import index_path, load_index
from magtuai.contracts import Contracts, default_directory
from magtuai.knowledge.corpus import load_active


def report(root, day):
    sources, chunks, digest = load_active(root, as_of=day)
    topics = {row["source_id"]: row["topic"] for row in sources}
    source_counts = Counter(topics.values())
    chunk_counts = Counter(topics[row["source_id"]] for row in chunks)
    texts = [row["text"] for row in chunks]
    totals = {}
    for key in ("sources", "chunks"):
        with (root / f"{key}.jsonl").open(encoding="utf-8") as file:
            totals[key] = sum(1 for line in file if line.strip())
    return {
        "as_of": day.isoformat(),
        "knowledge_digest": digest,
        "total": totals,
        "active": {"sources": len(sources), "chunks": len(chunks),
                   "characters": sum(map(len, texts)), "words": sum(len(t.split()) for t in texts)},
        "by_source_topic": {
            name: {"sources": source_counts[name], "chunks": chunk_counts[name]}
            for name in sorted(source_counts)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", type=Path, default=Path("knowledge"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--as-of", type=date.fromisoformat)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--installed-index", action="store_true",
                        help="Verify the configured SQLite index against the selected corpus")
    args = parser.parse_args()
    if args.installed_index and not args.check:
        parser.error("--installed-index requires --check")
    if args.check:
        expected = json.loads(args.check.read_text(encoding="utf-8"))
        actual = report(args.kb, date.fromisoformat(expected["as_of"]))
        if actual != expected:
            raise SystemExit(f"Snapshot mismatch. Current digest: {actual['knowledge_digest']}")
        if args.installed_index:
            path = index_path(Contracts(default_directory()))
            with closing(load_index(path)) as index:
                if index.knowledge_digest != actual["knowledge_digest"]:
                    raise SystemExit(f"Wrong SQLite snapshot. Rebuild index --as-of {actual['as_of']}")
        print(actual["knowledge_digest"])
    else:
        print(json.dumps(report(args.kb, args.as_of), indent=2, ensure_ascii=False))
