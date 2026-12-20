"""Query side of the pipeline: rewrite a follow-up into a standalone search, split a multi-part question
into sub-questions, and the search function that ties these to retrieval and reranking.

Two model calls, no chat memory: the caller passes the last turns as plain text ("Q: ... A: ...").
Calls are cached on disk (`.cache/llm.json`, gitignored) so an eval rerun costs nothing and gives the same text.
"""
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Protocol

from askdocs.retrieve import MODES, Hit, rrf

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "llm.json"

REWRITE_SYSTEM = (
    "You rewrite the last question of a conversation into one standalone search query for a document search. "
    "Resolve pronouns and omitted subjects from the conversation. Keep names, numbers and product words exactly. "
    "If the question is already standalone, return it unchanged. Output only the query, nothing else."
)
DECOMPOSE_SYSTEM = (
    "Decide whether a question needs facts from several different documents or topics. "
    "If it does, split it into 2 to 4 short, standalone sub-questions, each answerable on its own. "
    "If it asks about one thing, return the question unchanged as a single item. "
    "Output only a JSON array of strings."
)


class Llm(Protocol):
    def __call__(self, system: str, user: str) -> str: ...


class AnthropicLlm:
    """One short model call. Needs ANTHROPIC_API_KEY in the environment or .env."""

    def __init__(self, model: str = "claude-haiku-5-5", max_tokens: int = 300):
        self.model, self.max_tokens = model, max_tokens
        self.cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
        self.calls = 0
        self._client = None

    def __call__(self, system: str, user: str) -> str:
        key = hashlib.sha256(json.dumps([self.model, system, user]).encode()).hexdigest()
        if key not in self.cache:
            if self._client is None:
                from dotenv import load_dotenv
                load_dotenv()
                if not os.environ.get("ANTHROPIC_API_KEY"):
                    raise RuntimeError("ANTHROPIC_API_KEY is not set (put it in .env)")
                import anthropic
                self._client = anthropic.Anthropic()
            r = self._client.messages.create(model=self.model, max_tokens=self.max_tokens, temperature=0,
                                             system=system, messages=[{"role": "user", "content": user}])
            self.cache[key] = r.content[0].text.strip()
            self.calls += 1
            CACHE.parent.mkdir(exist_ok=True)
            CACHE.write_text(json.dumps(self.cache, indent=0))
        return self.cache[key]


def rewrite(llm: Llm, question: str, history: str) -> str:
    """Standalone search query. No history means nothing to resolve, so no model call."""
    if not history.strip():
        return question
    out = llm(REWRITE_SYSTEM, f"Conversation so far:\n{history}\n\nLast question: {question}")
    return out.strip().strip('"') or question


def decompose(llm: Llm, question: str) -> list[str]:
    out = llm(DECOMPOSE_SYSTEM, question)
    m = re.search(r"\[.*\]", out, re.S)
    try:
        subs = [s.strip() for s in json.loads(m.group(0)) if isinstance(s, str) and s.strip()] if m else []
    except json.JSONDecodeError:
        subs = []
    return subs[:4] or [question]


def pipeline(mode: str, reranker=None, llm: Llm | None = None, do_rewrite: bool = False,
             do_decompose: bool = False, depth: int = 50):
    """A search function: rewrite, split, search each part (rerank each part), merge with the whole question.
    `search.last` keeps what the last call did, for the evals and for the UI's "How this was found"."""

    def one(conn, emb, query, index, k):
        hits = MODES[mode](conn, emb, query, index, depth)
        return reranker.rerank(query, hits, k) if reranker else hits[:k]

    def search(conn, emb, question, index, k=10, history=""):
        q = rewrite(llm, question, history) if do_rewrite else question
        subs = decompose(llm, q) if do_decompose else [q]
        lists = [one(conn, emb, q, index, depth)]
        if len(subs) > 1 or subs[0] != q:
            lists += [one(conn, emb, s, index, depth) for s in subs]
        search.last = {"query": q, "sub_questions": subs if len(lists) > 1 else []}
        return (lists[0] if len(lists) == 1 else rrf(lists, depth))[:k]

    search.wants_history = True
    search.last = {}
    return search
