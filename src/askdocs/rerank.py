"""Reranking: a cross-encoder reads the question and one chunk together and scores how well the chunk
answers it. Slower than search (one model run per candidate) but much more precise, so it is used only
on the top candidates from the first stage."""
from askdocs.retrieve import MODES, Hit


class FastReranker:
    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.model = TextCrossEncoder(model)

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        scores = list(self.model.rerank(query, [h.text for h in hits]))
        order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(hits[i].doc_id, hits[i].ord, hits[i].text, hits[i].meta, float(scores[i])) for i in order]


def with_rerank(base: str, reranker, depth: int = 50):
    """A search function that takes the top `depth` of `base` and returns them reordered."""
    def search(conn, embedder, query, index, k=10):
        return reranker.rerank(query, MODES[base](conn, embedder, query, index, depth), k)
    return search
