"""Query side of the pipeline: rewrite a follow-up into a standalone search, split a multi-part question
into sub-questions, and the search function that ties these to retrieval and reranking.

Two model calls, no chat memory: the caller passes the last turns as plain text ("Q: ... A: ...").
Calls go through OpenRouter and are cached on disk by default (`.cache/llm.json`, gitignored): an eval rerun then costs nothing and changes in score come from retrieval, not from model wording. `cache=False` turns it off.
"""
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Protocol

import httpx

from askdocs.retrieve import MODES, Hit, bm25, dense, rrf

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


class OpenRouterLlm:
    """One short model call through OpenRouter (OpenAI-style API). Needs OPENROUTER_API_KEY in the environment or .env.
    cache=False asks the model fresh every time."""

    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, model: str = "anthropic/claude-haiku-5.5", max_tokens: int = 300, cache: bool = True):
        self.model, self.max_tokens, self.use_cache = model, max_tokens, cache
        self.cache = json.loads(CACHE.read_text()) if cache and CACHE.exists() else {}
        self.calls = 0

    def __call__(self, system: str, user: str) -> str:
        key = hashlib.sha256(json.dumps([self.model, system, user]).encode()).hexdigest()
        if key not in self.cache:
            from dotenv import load_dotenv
            load_dotenv()
            if not os.environ.get("OPENROUTER_API_KEY"):
                raise RuntimeError("OPENROUTER_API_KEY is not set (put it in .env)")
            text = ""
            for _ in range(3):  # the API sometimes returns empty content or a transient error; retry, never cache an empty answer
                r = httpx.post(self.URL, timeout=60, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                               json={"model": self.model, "max_tokens": self.max_tokens, "temperature": 0,
                                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
                if r.status_code >= 500 or r.status_code == 429:
                    continue
                r.raise_for_status()
                text = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if text:
                    break
            if not text:
                return ""
            self.cache[key] = text
            self.calls += 1
            if self.use_cache:
                CACHE.parent.mkdir(exist_ok=True)
                disk = json.loads(CACHE.read_text()) if CACHE.exists() else {}  # another instance (answer vs judge) may have written
                CACHE.write_text(json.dumps({**disk, **self.cache}, indent=0))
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


def interleave(lists: list[list[Hit]], k: int) -> list[Hit]:
    """Round robin: the best chunk of each list in turn, skipping repeats. Unlike RRF this does not reward chunks that
    appear in several lists, which pushed generic chunks above the one specific chunk each sub-question found."""
    out, seen = [], set()
    for rank in range(max(map(len, lists))):
        for lst in lists:
            if rank < len(lst) and (lst[rank].doc_id, lst[rank].ord) not in seen:
                seen.add((lst[rank].doc_id, lst[rank].ord)); out.append(lst[rank])
    return out[:k]


def pipeline(mode: str, reranker=None, llm: Llm | None = None, do_rewrite: bool = False,
             do_decompose: bool = False, depth: int = 50):
    """A search function: rewrite, split, search each part (rerank each part), round-robin merge, the whole question last.
    `search.last` keeps what the last call did (query, sub-questions, top 10 of each stage for the whole question), for the evals and for the UI's "How this was found"."""

    def one(conn, emb, query, index, k, record=False):
        stages = search.last["stages"] if record else None
        if record and mode == "hybrid":  # same as MODES["hybrid"], but keeps each stage's top 10 for the UI
            d, b = dense(conn, emb, query, index, depth), bm25(conn, emb, query, index, depth)
            hits = rrf([d, b], depth)
            stages.update({"dense": d[:10], "bm25": b[:10], "fusion": hits[:10]})
        else:
            hits = MODES[mode](conn, emb, query, index, depth)
            if record:
                stages[mode] = hits[:10]
        out = reranker.rerank(query, hits, k) if reranker else hits[:k]
        if record and reranker:
            stages["rerank"] = out[:10]
        return out

    def search(conn, emb, question, index, k=10, history=""):
        q = rewrite(llm, question, history) if do_rewrite else question
        subs = decompose(llm, q) if do_decompose else [q]
        split = len(subs) > 1
        search.last = {"query": q, "sub_questions": subs if split else [], "stages": {}}
        whole = one(conn, emb, q, index, depth, record=True)  # stages describe the whole-question search
        if not split:
            return whole[:k]
        return interleave([one(conn, emb, s, index, depth) for s in subs] + [whole], k)

    search.wants_history = True
    search.last = {}
    return search
