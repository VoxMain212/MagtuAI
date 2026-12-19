"""Build and atomically install a validated SQLite FTS5 index."""

from contextlib import closing
from datetime import date
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from .corpus import canonical_json, load_active
from .retriever import INDEX_VERSION, SQLiteRetriever, tokens


def build_index(kb_dir: Path, index_path: Path, *, as_of: date) -> str:
    sources, chunks, digest = load_active(kb_dir, as_of=as_of)
    names = {source["source_id"]: source["title"] for source in sources}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{index_path.name}.", suffix=".tmp",
                            dir=index_path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        try:
            with closing(sqlite3.connect(temp)) as database, database:
                database.executescript(f"""
                    PRAGMA user_version = {INDEX_VERSION};
                    PRAGMA foreign_keys = ON;
                    CREATE TABLE metadata(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL);
                    CREATE TABLE sources(source_id TEXT PRIMARY KEY NOT NULL, record TEXT NOT NULL);
                    CREATE TABLE chunks(chunk_id TEXT PRIMARY KEY NOT NULL, source_id TEXT NOT NULL,
                        record TEXT NOT NULL, FOREIGN KEY(source_id) REFERENCES sources(source_id));
                    CREATE VIRTUAL TABLE entries USING fts5(chunk_id UNINDEXED, normalized);
                """)
                database.executemany("INSERT INTO metadata VALUES (?, ?)", (
                    ("knowledge_digest", digest), ("as_of", as_of.isoformat()),
                ))
                database.executemany("INSERT INTO sources VALUES (?, ?)", (
                    (source["source_id"], canonical_json(source)) for source in sources
                ))
                database.executemany("INSERT INTO chunks VALUES (?, ?, ?)", (
                    (chunk["chunk_id"], chunk["source_id"], canonical_json(chunk)) for chunk in chunks
                ))
                database.executemany("INSERT INTO entries VALUES (?, ?)", (
                    (chunk["chunk_id"], " ".join(tokens(
                        f"{names[chunk['source_id']]} {chunk['section']} {chunk['text']}"
                    ))) for chunk in chunks
                ))
                if database.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise ValueError("SQLite foreign key check failed")
                observed = tuple(database.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                                 for table in ("sources", "chunks", "entries"))
                if observed != (len(sources), len(chunks), len(chunks)):
                    raise ValueError("SQLite snapshot count mismatch")
                database.execute("INSERT INTO entries(entries) VALUES ('integrity-check')")
        except sqlite3.Error as exc:
            raise ValueError(f"SQLite FTS5 index build failed: {exc}") from exc
        with closing(SQLiteRetriever(temp)) as retriever:
            if retriever.knowledge_digest != digest:
                raise ValueError("SQLite knowledge digest mismatch")
        with temp.open("rb") as file:
            os.fsync(file.fileno())
        os.replace(temp, index_path)
    finally:
        temp.unlink(missing_ok=True)
    return digest
