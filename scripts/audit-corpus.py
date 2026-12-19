"""Reproduce the final corpus counts without modifying the snapshot."""
import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.parse import urlsplit

from magtuai.knowledge.corpus import load_active


def read_jsonl(text):
    return [json.loads(line) for line in text.splitlines()]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--kb-dir", type=Path, default=Path("knowledge"))
parser.add_argument("--as-of", type=date.fromisoformat, required=True)
parser.add_argument("--baseline", help="Git revision to compare fragment identifiers")
args = parser.parse_args()
active_sources, active_chunks, digest = load_active(args.kb_dir, as_of=args.as_of)
sources, chunks = (read_jsonl((args.kb_dir / f"{stem}.jsonl").read_text(encoding="utf-8"))
                   for stem in ("sources", "chunks"))
by_id = {row["source_id"]: row for row in sources}
active_ids = {row["source_id"] for row in active_sources}
counts = {topic: {"sources": 0, "active_sources": 0, "chunks": 0, "active_chunks": 0}
          for topic in sorted({s["topic"] for s in sources})}
for source in sources:
    topic = counts[source["topic"]]
    topic["sources"] += 1
    topic["active_sources"] += source["source_id"] in active_ids
for chunk in chunks:
    topic = counts[by_id[chunk["source_id"]]["topic"]]
    topic["chunks"] += 1
    topic["active_chunks"] += chunk["source_id"] in active_ids

def is_pdf(source):
    path = urlsplit(source["url"]).path.lower()
    return path.endswith(".pdf") or "/send/" in path


urls = Counter()
for source in sources:
    url = urlsplit(source["url"])
    host = re.sub(r"^www\.", "", url.hostname or "")
    urls[(host, url.path.rstrip("/"), url.query)] += 1
if any(count > 1 for count in urls.values()):
    raise SystemExit("Повтор URL без учёта www, протокола, фрагмента и конечного /")
normalized = {}
for chunk in chunks:
    key = " ".join(unicodedata.normalize("NFKC", chunk["text"]).casefold().split())
    normalized.setdefault(key, []).append(chunk["chunk_id"])


def volume(records):
    texts = [row["text"] for row in records]
    return {"characters": sum(map(len, texts)),
            "words": sum(len(re.findall(r"[^\W_]+(?:[-’'][^\W_]+)*", t)) for t in texts),
            "chunks": len(texts), "longest_chunk_characters": max(map(len, texts), default=0)}


result = {"date": args.as_of.isoformat(), "digest": digest,
          "source_records": len(sources), "active_sources": len(active_sources),
          "pdf_document_urls": sum(map(is_pdf, sources)),
          "web_page_urls": sum(not is_pdf(source) for source in sources),
          "active_pdf_document_urls": sum(map(is_pdf, active_sources)),
          "archived_sources": sum(s["state"] == "archived" for s in sources),
          "inactive_non_archive": sum(s["state"] != "archived" and s["source_id"] not in active_ids
                                      for s in sources),
          "total": volume(chunks), "active": volume(active_chunks), "topics": counts,
          "exact_text_duplicates": [ids for ids in normalized.values() if len(ids) > 1]}
if args.baseline:
    previous = read_jsonl(subprocess.check_output(
        ["git", "show", f"{args.baseline}:knowledge/chunks.jsonl"], encoding="utf-8"))
    before = {row["chunk_id"]: row for row in previous}
    after = {row["chunk_id"]: row for row in chunks}
    result["baseline"] = {"revision": args.baseline, "retained": len(before.keys() & after.keys()),
                          "added": sorted(after.keys() - before.keys()),
                          "removed": sorted(before.keys() - after.keys()),
                          "changed_existing": sorted(key for key in before.keys() & after.keys()
                                                     if before[key] != after[key])}
print(json.dumps(result, ensure_ascii=False, indent=2))
