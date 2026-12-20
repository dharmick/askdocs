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


def score_case(hits: list[Hit], evidence: list[str], prefix: str, ks=(1, 5, 10)) -> dict:
    # rel[i][j]: does hit i cover evidence item j
    rel = [[covers(h, e, prefix) for e in evidence] for h in hits]
    out = {}
    for k in ks:
        out[f"recall@{k}"] = sum(any(r[j] for r in rel[:k]) for j in range(len(evidence))) / len(evidence)
    first = next((i for i, r in enumerate(rel) if any(r)), None)
    out["mrr"] = 1 / (first + 1) if first is not None else 0.0
    gains = [1 if any(r) else 0 for r in rel[:10]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(evidence), 10)))
    out["ndcg@10"] = dcg / ideal
    return out


def run(conn, embedder, index: str, cases_path: Path, prefix: str, search=None, k: int = 10) -> list[dict]:
    search = search or MODES["dense"]
    rows = []
    for c in csv.DictReader(cases_path.open()):
        if c["answerable"] != "yes" or c["type"] == "vague":  # vague needs query rewriting from history
            continue
        ev = c["evidence"].split(" || ")
        t0 = time.perf_counter()
        hits = search(conn, embedder, c["question"], index, k)
        ms = (time.perf_counter() - t0) * 1000
        rows.append({"id": c["id"], "type": c["type"], "latency_ms": round(ms, 1), **score_case(hits, ev, prefix)})
    return rows


def summarize(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k not in ("id", "type")]
    def mean(rs): return {k: round(sum(r[k] for r in rs) / len(rs), 3) for k in keys}
    by = {"all": mean(rows)}
    for t in sorted({r["type"] for r in rows}):
        by[t] = mean([r for r in rows if r["type"] == t])
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--tag", default="run")
    ap.add_argument("--mode", default="dense", choices=list(MODES))
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5"); ap.add_argument("--dim", type=int, default=384)
    a = ap.parse_args()
    from askdocs.embed import FastEmbedder
    conn, emb = db.connect(), FastEmbedder(a.model, a.dim)
    rows = run(conn, emb, a.index, ROOT / "evals" / "cases_tarang.csv", prefix="", search=MODES[a.mode])
    summ = summarize(rows)
    out = ROOT / "evals" / "results" / f"{time.strftime('%Y%m%d-%H%M')}-{a.tag}"
    out.with_suffix(".json").write_text(json.dumps({"index": a.index, "mode": a.mode, "model": a.model, "summary": summ}, indent=1))
    with out.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for t, m in summ.items():
        print(f"{t:12} n={sum(1 for r in rows if t in ('all', r['type']))!s:3} " + "  ".join(f"{k}={v}" for k, v in m.items() if k != "latency_ms"))


if __name__ == "__main__":
    main()
