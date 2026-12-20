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


def lift(hits: list[Hit], k: int) -> list[Hit]:
    """Hierarchical indexes: swap each matched child for its parent, keep the best child per parent, cut to k.
    Other indexes pass through unchanged."""
    out, seen = [], set()
    for h in hits:
        if "parent" in h.meta:
            key = (h.doc_id, h.meta["parent_ord"])
            if key in seen:
                continue
            seen.add(key)
            h = Hit(h.doc_id, h.meta["parent_ord"], h.meta["parent"], {x: v for x, v in h.meta.items() if x not in ("parent", "parent_ord")}, h.score)
        out.append(h)
    return out[:k]


FETCH_MORE = 4  # children fetched per wanted result: several children often share one parent


def dense(conn, embedder: Embedder, query: str, index: str, k: int = 10) -> list[Hit]:
    q = embedder.embed_query(query)
    rows = conn.execute(
        f"SELECT doc_id, ord, text, meta, 1 - (embedding <=> %s::vector) AS score FROM {db.table(index)} "
        "ORDER BY embedding <=> %s::vector LIMIT %s", (q, q, k * FETCH_MORE)).fetchall()
    return lift([Hit(*r) for r in rows], k)


# ---- BM25 (keyword search), own implementation -------------------------------------------------
import math
import re
from collections import Counter, defaultdict

_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BM25:
    """Okapi BM25. A chunk scores higher when it has more of the query's words, rare words count more
    (idf), repeats of a word help with diminishing returns (k1), and long chunks are discounted (b)."""

    def __init__(self, rows: list[tuple], k1: float = 1.5, b: float = 0.75):
        self.rows, self.k1, self.b = rows, k1, b  # rows: (doc_id, ord, text, meta)
        self.tf = [Counter(tokenize(r[2])) for r in rows]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(len(rows), 1)
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, t in enumerate(self.tf):
            for w in t: self.postings[w].append(i)
        n = len(rows)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.postings.items()}

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores: dict[int, float] = defaultdict(float)
        for w in set(tokenize(query)):
            for i in self.postings.get(w, ()):
                f = self.tf[i][w]
                scores[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        top = sorted(scores, key=scores.get, reverse=True)[:k]
        return [Hit(*self.rows[i], scores[i]) for i in top]


_bm25_cache: dict[tuple, BM25] = {}


def _bm25_for(conn, index: str) -> BM25:
    t = db.table(index)
    n, last = conn.execute(f"SELECT count(*), coalesce(max(id), 0) FROM {t}").fetchone()
    key = (index, n, last)  # changes whenever the chunk table changes, so the cache cannot go stale
    if key not in _bm25_cache:
        _bm25_cache.clear()
        _bm25_cache[key] = BM25(conn.execute(f"SELECT doc_id, ord, text, meta FROM {t} ORDER BY id").fetchall())
    return _bm25_cache[key]


def bm25(conn, embedder, query: str, index: str, k: int = 10) -> list[Hit]:
    return lift(_bm25_for(conn, index).search(query, k * FETCH_MORE), k)


def rrf(rankings: list[list[Hit]], k: int = 10, c: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: a chunk's score is the sum over lists of 1/(c + rank). Needs no score scaling."""
    score: dict[tuple, float] = defaultdict(float)
    keep: dict[tuple, Hit] = {}
    for lst in rankings:
        for rank, h in enumerate(lst, 1):
            key = (h.doc_id, h.ord)
            score[key] += 1 / (c + rank); keep.setdefault(key, h)
    top = sorted(score, key=score.get, reverse=True)[:k]
    return [Hit(keep[x].doc_id, keep[x].ord, keep[x].text, keep[x].meta, score[x]) for x in top]


def hybrid(conn, embedder, query: str, index: str, k: int = 10, depth: int = 50) -> list[Hit]:
    return rrf([dense(conn, embedder, query, index, depth), bm25(conn, embedder, query, index, depth)], k)


MODES = {"dense": dense, "bm25": bm25, "hybrid": hybrid}
