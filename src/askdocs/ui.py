"""Chat page for AskDocs (Streamlit). Run:  uv run streamlit run src/askdocs/ui.py

Streamlit reruns this whole file on every click or message. Two things keep that cheap and correct:
- st.session_state keeps the chat messages between reruns;
- st.cache_resource loads the models and the database connection once.
The page calls the same code the evals use: query.pipeline (rewrite, split, search, rerank), answer.answer, sync.sync_index.
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `streamlit run` finds the package without install

from askdocs import db
from askdocs.answer import answer
from askdocs.embed import FastEmbedder
from askdocs.query import OpenRouterLlm, pipeline
from askdocs.rerank import FastReranker
from askdocs.source import FolderSource, MultiSource
from askdocs.sync import sync_index

ROOT = Path(__file__).resolve().parents[2]
# index name -> chunker it was built with (sync must use the same one)
INDEXES = {"both_recursive_bge_small": "recursive", "both_fixed_bge_small": "fixed", "both_hier_bge_small": "hierarchical"}
RERANKERS = {
    "off": None,
    "MiniLM (small, fast, 80 MB)": "Xenova/ms-marco-MiniLM-L-6-v2",
    "bge-reranker-v2-m3 (big, best quality, about 13 s per question on CPU)": "BAAI/bge-reranker-v2-m3-int8",
}
STAGE_NAMES = {"dense": "Dense (meaning)", "bm25": "BM25 (keywords)", "fusion": "Fusion (RRF of the two)",
               "hybrid": "Hybrid", "rerank": "After reranker"}
HISTORY_TURNS = 3  # last turns given to rewriting and answering, so follow-up questions work


@st.cache_resource
def get_embedder():
    return FastEmbedder("BAAI/bge-small-en-v1.5", 384)


@st.cache_resource
def get_reranker(model: str):
    return FastReranker(model)


@st.cache_resource
def get_source():
    tarang, wiki = FolderSource(ROOT / "corpus" / "tarang"), FolderSource(ROOT / "data" / "wikipedia" / "docs")
    return MultiSource({"tarang": tarang, "wikipedia": wiki})


def get_conn():
    conn = st.session_state.get("conn")
    if conn is None or conn.closed:
        conn = st.session_state["conn"] = db.connect()
    return conn


def history_text() -> str:
    pairs, q = [], None
    for m in st.session_state.messages:
        if m["role"] == "user":
            q = m["text"]
        elif q is not None and not m.get("error"):
            pairs.append(f"Q: {q}\nA: {m['text']}")
    return "\n".join(pairs[-HISTORY_TURNS:])


def hit_row(rank: int, h) -> dict:
    return {"#": rank, "document": h.doc_id, "chunk": h.ord, "score": round(h.score, 4), "text": h.text[:110].replace("\n", " ")}


def run_question(question: str, cfg: dict) -> dict:
    llm = OpenRouterLlm(cfg["llm"], max_tokens=1000)  # reasoning tokens count against this limit; 400 cut answers short
    reranker = get_reranker(cfg["reranker"]) if cfg["reranker"] else None
    search = pipeline(cfg["mode"], reranker, llm, cfg["rewrite"], cfg["decompose"])
    history = history_text()
    t0 = time.perf_counter()
    hits = search(get_conn(), get_embedder(), question, cfg["index"], cfg["k"], history=history)
    t1 = time.perf_counter()
    trace = search.last
    r = answer(llm, trace["query"], hits, history)
    t2 = time.perf_counter()
    return {"role": "assistant", "text": r["text"], "refused": r["refused"], "cited": r["cited"],
            "sources": [{"doc_id": h.doc_id, "ord": h.ord, "meta": h.meta, "score": h.score, "text": h.text} for h in hits],
            "query": trace["query"], "sub_questions": trace["sub_questions"],
            "stages": {n: [hit_row(i, h) for i, h in enumerate(hs, 1)] for n, hs in trace["stages"].items()},
            "seconds": {"search": round(t1 - t0, 1), "answer": round(t2 - t1, 1)}, "config": cfg}


def show_assistant(m: dict):
    if m.get("error"):
        st.error(m["text"])
        return
    st.markdown(m["text"])
    if m["refused"]:
        st.caption("The model found no answer in the retrieved sources.")
    cited = set(m["cited"])
    st.caption("Sources (open one to read the chunk)")
    for i, s in enumerate(m["sources"]):
        where = ", ".join(f"{k} {v}" for k, v in s["meta"].items())
        tag = "  · cited" if i in cited else ""
        with st.expander(f"[{i + 1}] {s['doc_id']}{' (' + where + ')' if where else ''}{tag}"):
            st.text(s["text"])
            st.caption(f"chunk {s['ord']} · score {s['score']:.4f}")
    with st.expander("How this was found"):
        if m["query"] != m.get("asked"):
            st.markdown(f"**Searched for (rewritten):** {m['query']}")
        else:
            st.markdown(f"**Searched for:** {m['query']}")
        if m["sub_questions"]:
            st.markdown("**Split into:** " + " | ".join(m["sub_questions"]))
        c = m["config"]
        st.caption(f"index {c['index']} · {c['mode']} · reranker {'on' if c['reranker'] else 'off'} · "
                   f"search {m['seconds']['search']} s · answer {m['seconds']['answer']} s")
        st.caption("Top 10 after each stage, for the whole question. Scores differ per stage: cosine similarity, BM25, "
                   "RRF, reranker score. Only the final top results are sent to the model.")
        for name, rows in m["stages"].items():
            st.markdown(f"**{STAGE_NAMES.get(name, name)}**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def sidebar() -> dict:
    st.sidebar.header("Settings")
    index = st.sidebar.selectbox("Chunking index", list(INDEXES), help="How documents were cut into chunks. Recursive is the default.")
    mode = st.sidebar.selectbox("Retrieval mode", ["hybrid", "dense", "bm25"])
    rr = st.sidebar.selectbox("Reranker", list(RERANKERS), index=1)
    rewrite = st.sidebar.toggle("Rewrite follow-up questions", value=True)
    decompose = st.sidebar.toggle("Split multi-part questions", value=True)
    k = st.sidebar.slider("Chunks sent to the model", 3, 10, 5)
    llm = st.sidebar.text_input("Model (OpenRouter id)", "anthropic/claude-haiku-5.5")
    if st.sidebar.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.sidebar.divider()
    st.sidebar.header("Keep the index up to date")
    st.sidebar.caption("Compares the folder with the index and re-embeds only added or changed documents. "
                       "Nothing runs on a schedule.")
    col1, col2 = st.sidebar.columns(2)
    check, sync = col1.button("Check changes"), col2.button("Sync now", type="primary")
    if check or sync:
        with st.sidebar, st.spinner("Syncing..." if sync else "Checking..."):
            try:
                rep = sync_index(get_conn(), get_source(), index, INDEXES[index], get_embedder(), dry_run=not sync)
                st.session_state["sync_report"] = {"index": index, "dry_run": not sync, **rep}
            except Exception as e:  # show the reason (for example: no recorded versions) instead of a stack trace
                st.session_state["sync_report"] = {"index": index, "error": str(e)}
    rep = st.session_state.get("sync_report")
    if rep:
        if "error" in rep:
            st.sidebar.error(rep["error"])
        else:
            st.sidebar.markdown(f"**{'Would change' if rep['dry_run'] else 'Synced'}** `{rep['index']}`")
            a, c = st.sidebar.columns(2)
            a.metric("Added", len(rep["added"])); c.metric("Changed", len(rep["changed"]))
            d, u = st.sidebar.columns(2)
            d.metric("Deleted", len(rep["deleted"])); u.metric("Unchanged", rep["unchanged"])
            if not rep["dry_run"]:
                st.sidebar.caption(f"{rep['chunks_written']} chunks written, {rep['chunks_removed']} removed, {rep['seconds']} s")
            names = rep["added"] + rep["changed"] + rep["deleted"]
            if names:
                st.sidebar.caption("Documents: " + ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else ""))
            if rep.get("skipped"):
                st.sidebar.warning("Could not read: " + ", ".join(rep["skipped"]))
    return {"index": index, "mode": mode, "reranker": RERANKERS[rr], "rewrite": rewrite, "decompose": decompose,
            "k": k, "llm": llm}


def main():
    st.set_page_config(page_title="AskDocs", layout="wide")
    st.title("AskDocs")
    st.caption("Ask questions about the Tarang Threads company documents and 1,000 Wikipedia pages on Indian history. "
               "Answers cite their sources, or say the documents do not contain the answer.")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    cfg = sidebar()
    if not os.environ.get("OPENROUTER_API_KEY"):
        st.error("OPENROUTER_API_KEY is missing. Put it in .env and restart the page.")
        st.stop()
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["text"])
            else:
                show_assistant(m)
    if q := st.chat_input("Ask a question, e.g. What is the return window for lehengas?"):
        with st.chat_message("user"):
            st.markdown(q)
        user = {"role": "user", "text": q}
        with st.chat_message("assistant"):
            with st.spinner("Searching and answering..."):
                try:
                    m = run_question(q, cfg) | {"asked": q}
                except Exception as e:
                    m = {"role": "assistant", "text": f"Something failed: {e}", "error": True}
            show_assistant(m)
        st.session_state.messages += [user, m]


main()
