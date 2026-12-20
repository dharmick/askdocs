"""Ask one question from the terminal and see what happens inside: rewritten query, sub-questions, the sources, the answer.

    uv run python -m askdocs.ask "what is the return window?"
    uv run python -m askdocs.ask "and for lehengas?" --history "Q: What is the return window? A: 10 days."
"""
import argparse

from askdocs import db
from askdocs.answer import answer, format_sources
from askdocs.embed import FastEmbedder
from askdocs.query import OpenRouterLlm, pipeline
from askdocs.rerank import FastReranker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question"); ap.add_argument("--history", default="")
    ap.add_argument("--index", default="both_recursive_bge_small"); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--reranker", default="Xenova/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--llm", default="anthropic/claude-haiku-5.5", help="OpenRouter model id for rewrite, split and answer")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    llm = OpenRouterLlm(a.llm, max_tokens=1000, cache=not a.no_cache)
    search = pipeline("hybrid", FastReranker(a.reranker), llm, True, True)
    hits = search(db.connect(), FastEmbedder("BAAI/bge-small-en-v1.5", 384), a.question, a.index, a.k, history=a.history)
    t = search.last
    print(f"query: {t['query']}")
    if t["sub_questions"]:
        print("sub-questions: " + " | ".join(t["sub_questions"]))
    print("\n" + format_sources(hits)[:6000] + "\n")
    r = answer(llm, t["query"], hits, a.history)
    print(f"ANSWER{' (refused)' if r['refused'] else ''}: {r['text']}\ncited: {[hits[i].doc_id for i in r['cited']]}")


if __name__ == "__main__":
    main()
