"""Incremental sync: bring an index up to date with its source without rebuilding it.

Compare the source's document versions with the versions stored in `docs_<index>`:
  new id            -> added: parse, chunk, embed, store
  different version -> changed: remove the old chunks, then do the same as for added
  id gone           -> deleted: remove its chunks
  same version      -> untouched (this is why a sync of 1,000 unchanged pages takes seconds, not an hour)
Each document is replaced in one transaction, so a crash never leaves a document half old and half new.
A file that cannot be parsed is skipped and reported; its old chunks are removed so stale text is never served.
"""
import json
import time

from askdocs import db
from askdocs.chunk import CHUNKERS
from askdocs.embed import Embedder
from askdocs.parse import parse
from askdocs.source import Source


def adopt(conn, source: Source, index: str) -> int:
    """One-time, for an index built before versions were recorded: record the source's current versions for every
    document already in the index. Only correct if the index was built from the files as they are now."""
    db.create_docs_table(conn, index)
    current = {r.id: r.version for r in source.list()}
    rows = conn.execute(f"SELECT doc_id, count(*) FROM {db.table(index)} GROUP BY doc_id").fetchall()
    with conn.cursor() as cur:
        cur.executemany(f"INSERT INTO {db.docs_table(index)} (doc_id, version, chunks) VALUES (%s,%s,%s) "
                        "ON CONFLICT (doc_id) DO UPDATE SET version = EXCLUDED.version, chunks = EXCLUDED.chunks",
                        [(d, current.get(d, ""), n) for d, n in rows])
    return len(rows)


def plan(conn, source: Source, index: str) -> dict:
    db.create_docs_table(conn, index)
    stored = dict(conn.execute(f"SELECT doc_id, version FROM {db.docs_table(index)}").fetchall())
    if not stored and conn.execute(f"SELECT 1 FROM {db.table(index)} LIMIT 1").fetchone():
        raise RuntimeError(f"index {index} has chunks but no recorded versions (built before sync existed): run adopt once, "
                           "or rebuild it")
    current = {r.id: r.version for r in source.list()}
    return {"added": sorted(current.keys() - stored.keys()),
            "changed": sorted(i for i in current.keys() & stored.keys() if current[i] != stored[i]),
            "deleted": sorted(stored.keys() - current.keys()),
            "unchanged": sum(1 for i in current.keys() & stored.keys() if current[i] == stored[i]),
            "versions": current}


def sync_index(conn, source: Source, index: str, chunker: str, embedder: Embedder, size: int = 1000,
               overlap: int = 150, batch: int = 64, dry_run: bool = False) -> dict:
    t0 = time.perf_counter()
    p = plan(conn, source, index)
    report = {k: p[k] for k in ("added", "changed", "deleted")} | {"unchanged": p["unchanged"], "chunks_written": 0,
                                                                  "chunks_removed": 0, "skipped": []}
    if dry_run:
        return report | {"dry_run": True}
    t, d = db.table(index), db.docs_table(index)
    for doc_id in p["deleted"] + p["changed"] + p["added"]:
        chunks = []
        if doc_id in p["versions"]:  # added or changed: prepare the new chunks first (slow part, outside the transaction)
            try:
                chunks = CHUNKERS[chunker](doc_id, parse(doc_id, source.read(doc_id)), size, overlap)
            except ValueError:
                report["skipped"].append(doc_id)
        vecs = []
        for i in range(0, len(chunks), batch):
            vecs += embedder.embed_documents([c.text for c in chunks[i:i + batch]])
        with conn.transaction():
            report["chunks_removed"] += conn.execute(f"DELETE FROM {t} WHERE doc_id = %s", (doc_id,)).rowcount
            conn.execute(f"DELETE FROM {d} WHERE doc_id = %s", (doc_id,))
            if chunks:
                with conn.cursor() as cur:
                    cur.executemany(f"INSERT INTO {t} (doc_id, ord, text, meta, embedding) VALUES (%s,%s,%s,%s::jsonb,%s)",
                                    [(c.doc_id, c.ord, c.text, json.dumps(c.meta), v) for c, v in zip(chunks, vecs)])
                conn.execute(f"INSERT INTO {d} (doc_id, version, chunks) VALUES (%s,%s,%s)",
                             (doc_id, p["versions"][doc_id], len(chunks)))
        report["chunks_written"] += len(chunks)
    return report | {"seconds": round(time.perf_counter() - t0, 1)}
