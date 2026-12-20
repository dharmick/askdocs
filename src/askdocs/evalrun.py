"""Retrieval evals. For each answerable case, run a search and score the ranked chunks.

A chunk counts as relevant for an evidence item when it comes from the evidence file and contains at
least 80% of the evidence quote's words (so a quote split across two chunks, or a spreadsheet row
rewritten as "header: value", still matches). Known limit: a wrong chunk of the right file that shares
those words also counts. Cases with no evidence (unanswerable) are skipped here; they need the answer step.

    uv run python -m askdocs.evalrun --index tarang_fixed_bge_small --tag baseline
"""
import argparse, csv, json, math, re, time
from pathlib import Path

from askdocs import db
from askdocs.retrieve import MODES, Hit

ROOT = Path(__file__).resolve().parents[2]
WORD = re.compile(r"\w+")


def covers(hit: Hit, evidence: str, source_prefix: str = "") -> bool:
    f, quote = evidence.split("::", 1)
    if hit.doc_id != source_prefix + f:
        return False
    q = set(WORD.findall(quote.lower()))
    return len(q & set(WORD.findall(hit.text.lower()))) >= 0.8 * len(q)


def score_case(hits: list[Hit], evidence: list[str], prefix: str, ks=(1, 5, 10, 20, 50)) -> dict:
    # rel[i][j]: does hit i cover evidence item j
    rel = [[covers(h, e, prefix) for e in evidence] for h in hits]
    out = {}
    for k in [x for x in ks if x <= max(len(hits), 10)]:
        out[f"recall@{k}"] = sum(any(r[j] for r in rel[:k]) for j in range(len(evidence))) / len(evidence)
    first = next((i for i, r in enumerate(rel) if any(r)), None)
    out["mrr"] = 1 / (first + 1) if first is not None else 0.0
    gains = [1 if any(r) else 0 for r in rel[:10]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(evidence), 10)))
    out["ndcg@10"] = dcg / ideal
    return out


def run(conn, embedder, index: str, cases_paths: list[Path], prefix: str, search=None, k: int = 10,
        include_vague: bool = False) -> list[dict]:
    """prefix = what the index puts before Tarang doc ids (empty for a Tarang-only index). Wikipedia evidence already carries 'wikipedia/'."""
    search = search or MODES["dense"]
    rows = []
    cases = [c for p in cases_paths for c in csv.DictReader(p.open())]
    for c in cases:
        if c["answerable"] != "yes" or (c["type"] == "vague" and not include_vague):  # vague needs rewriting from history
            continue
        ev = c["evidence"].split(" || ")
        t0 = time.perf_counter()
        hits = search(conn, embedder, c["question"], index, k, **({"history": c["history"]} if getattr(search, "wants_history", False) else {}))
        ms = (time.perf_counter() - t0) * 1000
        trace = getattr(search, "last", {})
        rows.append({"id": c["id"], "type": c["type"], "latency_ms": round(ms, 1),
                     **score_case(hits, ev, prefix if c["corpus"] == "tarang" else ""),
                     "query": trace.get("query", ""), "sub_questions": " | ".join(trace.get("sub_questions", []))})
    return rows


def summarize(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k not in ("id", "type", "query", "sub_questions")]
    def mean(rs): return {k: round(sum(r[k] for r in rs) / len(rs), 3) for k in keys}
    by = {"all": mean(rows)}
    for t in sorted({r["type"] for r in rows}):
        by[t] = mean([r for r in rows if r["type"] == t])
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--tag", default="run")
    ap.add_argument("--cases", default="tarang", choices=["tarang", "wikipedia", "all"])
    ap.add_argument("--prefix", default="", help="doc id prefix of the Tarang files in the index, e.g. tarang/")
    ap.add_argument("--mode", default="dense", choices=list(MODES))
    ap.add_argument("--rerank", default="", choices=["", "dense", "bm25", "hybrid"], help="rerank the top 50 of this mode")
    ap.add_argument("--reranker", default="Xenova/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--rewrite", action="store_true", help="rewrite follow-ups from history (also scores the vague cases)")
    ap.add_argument("--decompose", action="store_true", help="split multi-part questions into sub-questions")
    ap.add_argument("--include-vague", action="store_true", help="also score the vague follow-up cases (implied by --rewrite)")
    ap.add_argument("--llm", default="anthropic/claude-haiku-5.5", help="OpenRouter model id")
    ap.add_argument("--no-cache", action="store_true", help="ask the model fresh every time")
    ap.add_argument("--k", type=int, default=10, help="results kept per question (50 shows candidate recall)")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5"); ap.add_argument("--dim", type=int, default=384)
    a = ap.parse_args()
    from askdocs.embed import FastEmbedder
    conn, emb = db.connect(), FastEmbedder(a.model, a.dim)
    files = {"tarang": ["cases_tarang.csv"], "wikipedia": ["cases_wikipedia.csv"], "all": ["cases_tarang.csv", "cases_wikipedia.csv"]}[a.cases]
    search, rr = MODES[a.mode], None
    if a.rerank:
        from askdocs.rerank import FastReranker, with_rerank
        rr = FastReranker(a.reranker)
        search = with_rerank(a.rerank, rr)
    if a.rewrite or a.decompose:
        from askdocs.query import OpenRouterLlm, pipeline
        search = pipeline(a.rerank or a.mode, rr, OpenRouterLlm(a.llm, cache=not a.no_cache), a.rewrite, a.decompose)
    rows = run(conn, emb, a.index, [ROOT / "evals" / f for f in files], prefix=a.prefix, search=search, k=a.k,
               include_vague=a.rewrite or a.include_vague)
    summ = summarize(rows)
    out = ROOT / "evals" / "results" / f"{time.strftime('%Y%m%d-%H%M')}-{a.tag}"
    out.with_suffix(".json").write_text(json.dumps({"index": a.index, "mode": a.mode, "rerank": a.rerank, "reranker": a.reranker if a.rerank else None, "model": a.model, "rewrite": a.rewrite, "decompose": a.decompose, "llm": a.llm if (a.rewrite or a.decompose) else None, "summary": summ}, indent=1))
    with out.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for t, m in summ.items():
        print(f"{t:12} n={sum(1 for r in rows if t in ('all', r['type']))!s:3} " + "  ".join(f"{k}={v}" for k, v in m.items() if k != "latency_ms"))


if __name__ == "__main__":
    main()
