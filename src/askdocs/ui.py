"""AskDocs web page (Streamlit). Run:  uv run streamlit run src/askdocs/ui.py

Two pages: "Index" (pick a folder, embed it, see what is indexed, keep it in sync) and "Chat" (ask questions about an index).
Streamlit reruns this whole file on every click or message. Two things keep that cheap and correct:
- st.session_state keeps the chat messages between reruns;
- st.cache_resource loads the models once.
The page calls the same code the evals use: query.pipeline (rewrite, split, search, rerank), answer.answer, sync.sync_index.
"""
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `streamlit run` finds the package without install

from askdocs import db
from askdocs.answer import answer
from askdocs.docview import highlighted_html, page
from askdocs.embed import FastEmbedder
from askdocs.ingest import build_index
from askdocs.parse import PARSERS, parse
from askdocs.query import OpenRouterLlm, pipeline
from askdocs.rerank import FastReranker
from askdocs.source import FolderSource, MultiSource
from askdocs.sync import sync_index

import os

ROOT = Path(__file__).resolve().parents[2]
LEGACY = "corpus:both"  # the project's own data: Tarang documents plus the Wikipedia pages
LEGACY_INDEXES = {"both_recursive_bge_small": "recursive", "both_fixed_bge_small": "fixed", "both_hier_bge_small": "hierarchical"}
RERANKERS = {
    "off": None,
    "MiniLM (small, fast, 80 MB)": "Xenova/ms-marco-MiniLM-L-6-v2",
    "bge-reranker-v2-m3 (big, best quality, about 13 s per question on CPU)": "BAAI/bge-reranker-v2-m3-int8",
}
STAGE_NAMES = {"dense": "Dense (meaning)", "bm25": "BM25 (keywords)", "fusion": "Fusion (RRF of the two)", "hybrid": "Hybrid",
               "rerank": "After reranker", "sent": "Sent to the model"}
HISTORY_TURNS = 3  # last turns given to rewriting and answering, so follow-up questions work


# ---- shared resources ------------------------------------------------------------------------
@st.cache_resource
def get_embedder():
    return FastEmbedder("BAAI/bge-small-en-v1.5", 384)


@st.cache_resource
def get_reranker(model: str):
    return FastReranker(model)


def get_conn():
    conn = st.session_state.get("conn")
    if conn is None or conn.closed:
        conn = st.session_state["conn"] = db.connect()
        register_legacy(conn)
    return conn


def register_legacy(conn):
    """The three indexes built before the registry existed: add them once so they show up in the page."""
    registered = {i["name"] for i in db.list_indexes(conn)}
    for name, chunker in LEGACY_INDEXES.items():
        if name not in registered:
            try:
                conn.execute(f"SELECT 1 FROM {db.docs_table(name)} LIMIT 1")
            except Exception:
                continue
            db.register_index(conn, name, LEGACY, chunker)


def source_for(entry: dict):
    if entry["folder"] == LEGACY:
        return MultiSource({"tarang": FolderSource(ROOT / "corpus" / "tarang"),
                            "wikipedia": FolderSource(ROOT / "data" / "wikipedia" / "docs")})
    return FolderSource(entry["folder"])


def folder_label(entry: dict) -> str:
    return "Tarang documents + Wikipedia (project data)" if entry["folder"] == LEGACY else entry["folder"]


# ---- Index page ------------------------------------------------------------------------------
def browse_folder():
    """macOS folder picker (the page runs on your own Mac). Falls back to typing the path."""
    r = subprocess.run(["osascript", "-e", 'POSIX path of (choose folder with prompt "Choose the folder with your documents")'],
                       capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        st.session_state["folder_input"] = r.stdout.strip().rstrip("/")


def scan(folder: str):
    p = Path(folder).expanduser()
    if not folder.strip() or not p.is_dir():
        return None
    files = [f for f in p.rglob("*") if f.is_file() and not f.name.startswith(".") and f.relative_to(p).parts[0] != "_notes"]
    ext = Counter(f.suffix.lower().lstrip(".") or "(none)" for f in files)
    ok = sum(n for e, n in ext.items() if e in PARSERS)
    return {"path": p, "files": len(files), "supported": ok, "by_type": ext}


def index_page():
    st.title("Index")
    conn = get_conn()
    st.caption("Embed a folder of documents so you can chat with it. Supported: " + ", ".join(sorted(PARSERS)) + ".")

    st.subheader("Add a folder")
    c1, c2 = st.columns([6, 1], vertical_alignment="bottom")
    folder = c1.text_input("Folder", key="folder_input", placeholder="/Users/you/Documents/company-docs")
    if sys.platform == "darwin":
        c2.button("Browse...", on_click=browse_folder)
    info = scan(folder)
    if folder.strip() and info is None:
        st.warning("That folder does not exist.")
    elif info:
        types = ", ".join(f"{n} {e}" for e, n in info["by_type"].most_common())
        st.info(f"{info['files']} files found ({types}). {info['supported']} can be read; "
                f"{info['files'] - info['supported']} will be skipped.")
        o1, o2 = st.columns(2)
        chunker = o1.selectbox("Chunking", ["recursive", "fixed", "hierarchical"],
                               help="Recursive (cut at paragraph, line, sentence) is the default. Hierarchical makes about "
                                    "3 times as many chunks and was not clearly better in the evals.")
        default_name = "".join(ch if ch.isalnum() else "_" for ch in info["path"].name.lower()).strip("_")
        name = o2.text_input("Index name", f"{default_name}_{chunker}_bge_small", help="Letters, digits and underscore.")
        with st.expander("Advanced"):
            size = st.number_input("Chunk size (characters)", 200, 4000, 1000, 100)
            overlap = st.number_input("Overlap (characters)", 0, 1000, 150, 50)
            st.caption("Embedding model: BAAI/bge-small-en-v1.5, runs on this computer.")
        exists = name in {i["name"] for i in db.list_indexes(conn)}
        try:
            db.table(name)
            valid = True
        except ValueError:
            valid = False
            st.error("Index name: use lowercase letters, digits and underscore only.")
        if exists:
            st.warning("An index with this name exists. Building replaces it.")
        if st.button("Rebuild index" if exists else "Build index", type="primary",
                     disabled=not (valid and info["supported"])):
            bar = st.progress(0.0, text="Starting...")

            def progress(stage, done, total):
                frac = (done / max(total, 1)) * (0.1 if stage.startswith("Reading") else 0.9) + (0 if stage.startswith("Reading") else 0.1)
                bar.progress(min(frac, 1.0), text=f"{stage}: {done} of {total}")

            t0 = time.perf_counter()
            rep = build_index(conn, FolderSource(info["path"]), name, chunker, get_embedder(), int(size), int(overlap),
                              progress=progress)
            db.register_index(conn, name, str(info["path"]), chunker, int(size), int(overlap))
            bar.progress(1.0, text="Done")
            st.session_state["build_result"] = rep | {"folder": str(info["path"]), "seconds": round(time.perf_counter() - t0, 1)}

    r = st.session_state.get("build_result")
    if r:
        st.success(f"Index `{r['index']}` is ready: {r['documents']} documents, {r['chunks']} chunks, "
                   f"from {r['folder']} ({r['chunker']} chunking, {r['seconds']} s).")
        if r["skipped"]:
            st.warning(f"{len(r['skipped'])} files could not be read and were skipped: " + ", ".join(r["skipped"][:10]))

    st.subheader("Your indexes")
    indexes = db.list_indexes(conn)
    if not indexes:
        st.write("Nothing is indexed yet. Choose a folder above.")
        return
    st.dataframe(pd.DataFrame([{"Index": i["name"], "Folder": folder_label(i), "Chunking": i["chunker"],
                                "Documents": i["documents"], "Chunks": i["chunks"],
                                "Last synced": i["last_synced"].strftime("%Y-%m-%d %H:%M") if i["last_synced"] else ""}
                               for i in indexes]), hide_index=True, width="stretch")

    st.subheader("Keep an index up to date")
    st.caption("Compares the folder with the index and re-embeds only added or changed documents, and removes deleted ones. "
               "Nothing runs on a schedule.")
    entry = next(i for i in indexes if i["name"] == st.selectbox("Index", [i["name"] for i in indexes]))
    b1, b2, _ = st.columns([1, 1, 4])
    check, sync = b1.button("Check changes"), b2.button("Sync now", type="primary")
    if check or sync:
        with st.spinner("Syncing..." if sync else "Checking..."):
            try:
                rep = sync_index(conn, source_for(entry), entry["name"], entry["chunker"], get_embedder(),
                                 entry["size"], entry["overlap"], dry_run=not sync)
                st.session_state["sync_report"] = {"index": entry["name"], "dry_run": not sync, **rep}
            except Exception as e:  # show the reason (for example: the folder is gone) instead of a stack trace
                st.session_state["sync_report"] = {"index": entry["name"], "error": str(e)}
    rep = st.session_state.get("sync_report")
    if rep:
        if "error" in rep:
            st.error(rep["error"])
        else:
            st.markdown(f"**{'Would change' if rep['dry_run'] else 'Synced'}** `{rep['index']}`")
            m = st.columns(4)
            m[0].metric("Added", len(rep["added"])); m[1].metric("Changed", len(rep["changed"]))
            m[2].metric("Deleted", len(rep["deleted"])); m[3].metric("Unchanged", rep["unchanged"])
            if not rep["dry_run"]:
                st.caption(f"{rep['chunks_written']} chunks written, {rep['chunks_removed']} removed, {rep['seconds']} s")
            names = rep["added"] + rep["changed"] + rep["deleted"]
            if names:
                st.caption("Documents: " + ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else ""))
            if rep.get("skipped"):
                st.warning("Could not read: " + ", ".join(rep["skipped"]))

    with st.expander(f"Documents in {entry['name']}"):
        rows = conn.execute(f"SELECT doc_id, chunks, synced_at FROM {db.docs_table(entry['name'])} ORDER BY doc_id").fetchall()
        st.dataframe(pd.DataFrame(rows, columns=["Document", "Chunks", "Indexed at"]), hide_index=True, width="stretch")


# ---- Chat page -------------------------------------------------------------------------------
def history_text() -> str:
    pairs, q = [], None
    for m in st.session_state.messages:
        if m["role"] == "user":
            q = m["text"]
        elif q is not None and not m.get("error"):
            pairs.append(f"Q: {q}\nA: {m['text']}")
    return "\n".join(pairs[-HISTORY_TURNS:])


def hit_row(rank: int, h, n: int = 160) -> dict:
    return {"#": rank, "document": h.doc_id, "chunk": h.ord, "score": round(h.score, 4), "text": h.text[:n].replace("\n", " ")}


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
    stages = {n: [hit_row(i, h) for i, h in enumerate(hs, 1)] for n, hs in trace["stages"].items()}
    stages["sent"] = [hit_row(i, h, 220) | {"cited": "yes" if i - 1 in r["cited"] else ""} for i, h in enumerate(hits, 1)]
    return {"role": "assistant", "text": r["text"], "refused": r["refused"], "cited": r["cited"],
            "sources": [{"doc_id": h.doc_id, "ord": h.ord, "meta": h.meta, "score": h.score, "text": h.text} for h in hits],
            "query": trace["query"], "sub_questions": trace["sub_questions"], "stages": stages,
            "seconds": {"search": round(t1 - t0, 1), "answer": round(t2 - t1, 1)}, "config": cfg}


@st.dialog("Source document", width="large")
def show_document(index: str, doc_id: str, chunk: str, label: str):
    entry = next((i for i in db.list_indexes(get_conn()) if i["name"] == index), None)
    st.markdown(f"**{label}**  \n`{doc_id}`")
    try:
        data = source_for(entry).read(doc_id)
    except Exception:
        st.warning("The original file is not available any more (moved or deleted). The cited passage:")
        st.text(chunk)
        return
    blocks = parse(doc_id, data)
    body, found = highlighted_html(blocks, chunk)
    ext = doc_id.rsplit(".", 1)[-1].lower()
    tab_text, tab_orig = st.tabs(["Text with the cited passage highlighted", "Original file"])
    with tab_text:
        if not found:
            st.caption("The passage could not be located in the text; showing the whole document.")
        st.iframe(page(body), height=520)
    with tab_orig:
        if ext == "pdf":
            st.pdf(data, height=520)
        elif ext in ("html", "htm"):
            st.iframe(safe_html(data), height=520)
        elif ext == "md":
            st.markdown(data.decode("utf-8", "replace"))
        else:
            st.text(data.decode("utf-8", "replace"))


def safe_html(data: bytes) -> str:
    """The original HTML of a document, without scripts or embedded frames: the iframe shares the page's origin, and the
    files in the folder are not trusted."""
    soup = BeautifulSoup(data, "lxml")
    for t in soup(["script", "iframe", "object", "embed", "base"]):
        t.decompose()
    for t in soup.find_all(True):
        for a in [a for a in t.attrs if a.lower().startswith("on")]:
            del t.attrs[a]
    return str(soup)


def show_assistant(m: dict):
    if m.get("error"):
        st.error(m["text"])
        return
    st.markdown(m["text"])
    if m["refused"]:
        st.caption("The model found no answer in the retrieved sources.")
    if m["cited"]:
        st.caption("Cited sources (click to open the document)")
        cols = st.columns(min(len(m["cited"]), 3))
        for j, i in enumerate(m["cited"]):
            s = m["sources"][i]
            where = ", ".join(f"{k} {v}" for k, v in s["meta"].items())
            if cols[j % len(cols)].button(f"[{i + 1}] {s['doc_id'].rsplit('/', 1)[-1]}", key=f"cite-{m['id']}-{i}",
                                          help=s["doc_id"] + (f" ({where})" if where else ""), width="stretch"):
                show_document(m["config"]["index"], s["doc_id"], s["text"], f"[{i + 1}] {s['doc_id'].rsplit('/', 1)[-1]}"
                              + (f" ({where})" if where else ""))
    with st.expander("How this was found"):
        asked = m.get("asked")
        st.markdown(f"**Searched for{' (rewritten)' if m['query'] != asked else ''}:** {m['query']}")
        if m["sub_questions"]:
            st.markdown("**Split into:** " + " | ".join(m["sub_questions"]))
        c = m["config"]
        st.caption(f"index {c['index']} · {c['mode']} · reranker {'on' if c['reranker'] else 'off'} · "
                   f"search {m['seconds']['search']} s · answer {m['seconds']['answer']} s")
        st.caption("Top 10 after each stage, for the whole question. Scores differ per stage: cosine similarity, BM25, "
                   "RRF, reranker score. \"Sent to the model\" is what the model read, numbered as in the answer.")
        for name, rows in m["stages"].items():
            st.markdown(f"**{STAGE_NAMES.get(name, name)}**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


CHAT_HEIGHT = 520  # pixels; Streamlit cannot fill "the rest of the screen", so the message box has a fixed height


def chat_settings(indexes: list[dict]) -> dict:
    st.subheader("Settings")
    index = st.selectbox("Index", [i["name"] for i in indexes], help="Which embedded folder to ask about.")
    mode = st.selectbox("Retrieval mode", ["hybrid", "dense", "bm25"])
    rr = st.selectbox("Reranker", list(RERANKERS), index=1)
    rewrite = st.toggle("Rewrite follow-up questions", value=True)
    decompose = st.toggle("Split multi-part questions", value=True)
    k = st.slider("Chunks sent to the model", 3, 10, 5)
    llm = st.text_input("Model (OpenRouter id)", "anthropic/claude-haiku-5.5")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    return {"index": index, "mode": mode, "reranker": RERANKERS[rr], "rewrite": rewrite, "decompose": decompose, "k": k, "llm": llm}


def chat_page():
    indexes = db.list_indexes(get_conn())
    if not indexes:
        st.title("AskDocs")
        st.info("Nothing is indexed yet. Open the Index page and choose a folder first.")
        return
    if "messages" not in st.session_state:
        st.session_state.messages = []
    left, right = st.columns([3, 1], gap="large")
    with right:
        cfg = chat_settings(indexes)
    entry = next(i for i in indexes if i["name"] == cfg["index"])
    with left:
        st.subheader("AskDocs")
        st.caption(f"Asking {entry['documents']} documents from {folder_label(entry)}. "
                   "Answers cite their sources, or say the documents do not contain the answer.")
        if not os.environ.get("OPENROUTER_API_KEY"):
            st.error("OPENROUTER_API_KEY is missing. Put it in .env and restart the page.")
            st.stop()
        box = st.container(height=CHAT_HEIGHT, border=True)  # the messages scroll inside this box; the input stays below it
        q = st.chat_input("Ask a question about your documents")
    with box:
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                if m["role"] == "user":
                    st.markdown(m["text"])
                else:
                    show_assistant(m)
        if q:
            with st.chat_message("user"):
                st.markdown(q)
            user = {"role": "user", "text": q}
            with st.chat_message("assistant"):
                with st.spinner("Searching and answering..."):
                    try:
                        m = run_question(q, cfg) | {"asked": q}
                    except Exception as e:
                        m = {"role": "assistant", "text": f"Something failed: {e}", "error": True}
                m["id"] = len(st.session_state.messages) + 1
                show_assistant(m)
            st.session_state.messages += [user, m]


def main():
    st.set_page_config(page_title="AskDocs", layout="wide")
    has_index = bool(db.list_indexes(get_conn()))
    pg = st.navigation([st.Page(chat_page, title="Chat", url_path="chat", default=has_index),
                        st.Page(index_page, title="Index", url_path="index", default=not has_index)], position="sidebar")
    pg.run()


main()
