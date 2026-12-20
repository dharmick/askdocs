"""Embedding models. Local by default (fastembed, ONNX, no GPU, no API key)."""
from typing import Protocol


class Embedder(Protocol):
    dim: int
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """BAAI/bge-small-en-v1.5: 384 dimensions, about 130 MB. bge wants an instruction on queries, not on passages."""
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", dim: int = 384):
        from fastembed import TextEmbedding
        self.model, self.dim = TextEmbedding(model), dim

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.embed(texts, batch_size=32)]

    def embed_query(self, text):
        return next(iter(self.model.embed([self.QUERY_PREFIX + text]))).tolist()
