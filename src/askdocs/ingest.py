"""Build an index: read every document from a Source, parse, chunk, embed, store.
A full rebuild for now. Incremental sync (added, changed, deleted) comes with the S3 source."""
import json

from askdocs import db
from askdocs.chunk import CHUNKERS
from askdocs.embed import Embedder
from askdocs.parse import parse
from askdocs.source import Source


def build_index(conn, source: Source, index: str, chunker: str, embedder: Embedder,
                size: int = 1000, overlap: int = 150, batch: int = 64, progress=None) -> dict:
    """`progress(stage, done, total)` is called while reading documents and while embedding chunks (the UI's progress bar)."""
    db.create_index_table(conn, index, embedder.dim)
    t, chunks, skipped, docs = db.table(index), [], [], []
    refs = source.list()
    for n, ref in enumerate(refs, 1):
        if progress:
            progress("Reading documents", n, len(refs))
        try:
            blocks = parse(ref.id, source.read(ref.id))
        except ValueError:
            skipped.append(ref.id); continue
        made = CHUNKERS[chunker](ref.id, blocks, size, overlap)
        chunks += made
        docs.append((ref.id, ref.version, len(made)))
    with conn.cursor() as cur:
        cur.executemany(f"INSERT INTO {db.docs_table(index)} (doc_id, version, chunks) VALUES (%s,%s,%s)", docs)
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        vecs = embedder.embed_documents([c.text for c in part])
        if progress:
            progress("Embedding chunks", min(i + batch, len(chunks)), len(chunks))
        with conn.cursor() as cur:
            cur.executemany(f"INSERT INTO {t} (doc_id, ord, text, meta, embedding) VALUES (%s,%s,%s,%s::jsonb,%s)",
                            [(c.doc_id, c.ord, c.text, json.dumps(c.meta), v) for c, v in zip(part, vecs)])
    return {"index": index, "chunker": chunker, "documents": len(docs), "chunks": len(chunks), "skipped": skipped}
