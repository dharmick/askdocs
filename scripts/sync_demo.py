"""Sync demo and eval case: change a document, run sync, and the answer changes; delete one and it stops answering;
add one and it starts. Works on a temporary copy of the Tarang corpus, so the real files are never touched.

    uv run python scripts/sync_demo.py
Needs OPENROUTER_API_KEY (questions go through the full pipeline). Writes evals/results/<time>-sync-demo.json and exits
with an error if any step does not behave as expected."""
import json, shutil, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from askdocs import db
from askdocs.answer import answer
from askdocs.embed import FastEmbedder
from askdocs.ingest import build_index
from askdocs.query import OpenRouterLlm, pipeline
from askdocs.rerank import FastReranker
from askdocs.source import FolderSource
from askdocs.sync import sync_index

root = Path(__file__).resolve().parents[1]
INDEX = "demo_sync_tarang"
conn, emb, llm = db.connect(), FastEmbedder("BAAI/bge-small-en-v1.5", 384), OpenRouterLlm(max_tokens=400, cache=False)
search = pipeline("hybrid", FastReranker(), llm, False, False)
tmp = Path(tempfile.mkdtemp())
shutil.copytree(root / "corpus" / "tarang", tmp / "tarang")
src = FolderSource(tmp / "tarang")
steps, failed = [], []


def ask(q):
    hits = search(conn, emb, q, INDEX, 5)
    return answer(llm, q, hits)


def check(name, q, expect_in=(), expect_out=(), refuse=None):
    r = ask(q); text = r["text"].lower()
    ok = all(x.lower() in text for x in expect_in) and not any(x.lower() in text for x in expect_out) and (refuse is None or r["refused"] == refuse)
    steps.append({"step": name, "question": q, "answer": r["text"], "ok": ok})
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {r['text'][:140]}")
    if not ok: failed.append(name)


t0 = time.perf_counter()
build_index(conn, src, INDEX, "recursive", emb)
print(f"built index in {time.perf_counter() - t0:.1f}s")
check("before: COD fee", "What is the COD fee?", expect_in=["50"])
check("before: gift wrap", "How much is gift wrapping?", expect_in=["60"])
check("before: EMI", "Does Tarang offer EMI payments?", refuse=True)

cod = tmp / "tarang" / "policies" / "cod-policy.md"
cod.write_text(cod.read_text().replace("Rs 50 per order", "Rs 75 per order"))                   # changed
(tmp / "tarang" / "policies" / "gift-and-bulk-policy.md").unlink()                               # deleted
(tmp / "tarang" / "policies" / "emi-policy.md").write_text("# EMI policy\n\nTarang Threads offers no-cost EMI on orders above Rs 5,000, through Razorpay, for 3 or 6 months.\n")  # added
before_sync = ask("What is the COD fee?")["text"]
print("before sync, the index still says:", before_sync[:100])
rep = sync_index(conn, src, INDEX, "recursive", emb)
print(json.dumps(rep, indent=1))
steps.append({"step": "sync report", "report": rep, "ok": rep["added"] == ["policies/emi-policy.md"] and rep["changed"] == ["policies/cod-policy.md"]
              and rep["deleted"] == ["policies/gift-and-bulk-policy.md"] and rep["unchanged"] > 40})
if not steps[-1]["ok"]: failed.append("sync report")
check("after: COD fee changed", "What is the COD fee?", expect_in=["75"], expect_out=["Rs 50"])
check("after: gift wrap deleted", "How much is gift wrapping?", refuse=True)
check("after: EMI added", "Does Tarang offer EMI payments?", expect_in=["5,000"], refuse=False)
out = root / "evals" / "results" / f"{time.strftime('%Y%m%d-%H%M')}-sync-demo.json"
out.write_text(json.dumps({"index": INDEX, "failed": failed, "sync_seconds": rep.get("seconds"), "steps": steps}, indent=1))
conn.execute(f"DROP TABLE IF EXISTS {db.table(INDEX)}"); conn.execute(f"DROP TABLE IF EXISTS {db.docs_table(INDEX)}")
shutil.rmtree(tmp)
print("ALL STEPS OK" if not failed else f"FAILED: {failed}")
sys.exit(1 if failed else 0)
