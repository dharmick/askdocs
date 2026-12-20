"""Retrieval. The core is one function, retrieve(query, config), so it can be reused (for example by Store chat)."""
from dataclasses import dataclass

from askdocs import db
from askdocs.embed import Embedder


@dataclass
class Hit:
    doc_id: str
    ord: int
    text: str
    meta: dict
    score: float  # higher is better


def dense(conn, embedder: Embedder, query: str, index: str, k: int = 10) -> list[Hit]:
    q = embedder.embed_query(query)
    rows = conn.execute(
        f"SELECT doc_id, ord, text, meta, 1 - (embedding <=> %s::vector) AS score FROM {db.table(index)} "
        "ORDER BY embedding <=> %s::vector LIMIT %s", (q, q, k)).fetchall()
    return [Hit(*r) for r in rows]
