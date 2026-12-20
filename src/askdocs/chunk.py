"""Chunking. Sizes are in characters (about 4 per token), so no tokenizer is needed.

fixed: cut every `size` characters with `overlap`, ignoring structure. The baseline.
recursive: prefer to cut at paragraph, then line, then sentence, then word boundaries.
Both keep the Block's metadata and add the source name and a running chunk number.
"""
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from askdocs.parse import Block


@dataclass
class Chunk:
    doc_id: str
    ord: int
    text: str
    meta: dict = field(default_factory=dict)


def fixed(doc_id: str, blocks: list[Block], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    """Fixed-size windows over each block (the block's text is cut blindly)."""
    step = size - overlap
    out = []
    for b in blocks:
        for i in range(0, max(len(b.text) - overlap, 1), step):
            out.append(Chunk(doc_id, len(out), b.text[i:i + size], dict(b.meta)))
    return out


def recursive(doc_id: str, blocks: list[Block], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    sp = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                        separators=["\n\n", "\n", ". ", " ", ""])
    out = []
    for b in blocks:
        for t in sp.split_text(b.text):
            out.append(Chunk(doc_id, len(out), t, dict(b.meta)))
    return out


CHUNKERS = {"fixed": fixed, "recursive": recursive}
