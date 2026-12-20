# askdocs

RAG over company documents with measured quality. Scope and decisions: `~/Desktop/dharmik-os/strategy/demos/askdocs/scope.md`. Build order and log: `build-plan.md` in the same folder.

## Map
- `README.md`: what it is, architecture diagram (Mermaid), run steps, eval results with their margin of error, known gaps; keep its numbers in step with `evals/results/`
- `LICENSE`: AGPL-3.0 (PyMuPDF is AGPL; this is a demo, swap PyMuPDF before any client use)
- `pyproject.toml`: uv project (Python 3.12), package in `src/askdocs/`
- `compose.dev.yml`: local Postgres with pgvector on `127.0.0.1:5435`
- `.env.example`: variable names only
- `evals/cases_tarang.csv`: 78 Tarang questions with right answers and evidence quotes (made by `scripts/build_cases_tarang.py`, which also checks every quote exists in its file). Wikipedia cases and the sync case come later. `evals/results/`: one file per run
- `scripts/`: `build_cases_tarang.py` (eval cases), `convert_tarang_pdf.py` (12 Tarang .md files become real PDFs via headless Chrome), `prep_wikipedia.py` (clean pages, half to PDF), `fetch_wikipedia.py` (needs `WIKI_CONTACT` env var; polite, serial, resumable)
- `src/askdocs/source.py`: `Source` interface (`list` with id and version, `read`), `FolderSource` (version is SHA-256)
- `src/askdocs/parse.py`: md/txt, html, csv, pdf into `Block`s with heading or page (docx and xlsx dropped on purpose)
- `src/askdocs/chunk.py`: `fixed`, `recursive` and `hierarchical` chunkers (sizes in characters; hierarchical = small children searched, parent text returned)
- `src/askdocs/db.py`: connection, one `chunks_<index>` table per chunking variant (pgvector, HNSW cosine)
- `src/askdocs/embed.py`: `Embedder` interface; `FastEmbedder` = local bge-small (model download needed once)
- `src/askdocs/ingest.py`: `build_index` (parse, chunk, embed, store; full rebuild; records each document's version)
- `src/askdocs/sync.py`: incremental sync (`sync_index`: added, changed, deleted, unchanged by document version in `docs_<index>`; one transaction per document; `adopt` records versions for an index built before sync existed). `scripts/sync_index.py` runs it (`--dry-run`, `--adopt`); `scripts/sync_demo.py` is the sync eval case: edit, delete and add a file in a temp copy, sync, the answers change (needs `OPENROUTER_API_KEY`)
- `src/askdocs/retrieve.py`: `dense`, own `BM25`, `rrf` and `hybrid` search; `lift` swaps matched children for their parent (hierarchical index); `MODES` maps names to them
- `src/askdocs/answer_eval.py`: answer evals (answer + refusal + cited evidence, judged by a second model; `--no-cache` to rerun, `--max-tokens` default 1000); results in `evals/results/*-answers-*`
- `src/askdocs/evalrun.py`: retrieval evals (recall@1/5/10, MRR, nDCG@10 by question type); `python -m askdocs.evalrun --index <name> --mode dense|bm25|hybrid --cases tarang|wikipedia|all`
- `scripts/build_index.py`: build an index (`--corpus tarang|wikipedia|both --chunker fixed|recursive --index <name>`)
- `src/askdocs/rerank.py`: `FastReranker` (cross-encoder, default `ms-marco-MiniLM-L-6-v2`) and `with_rerank(base_mode)`; eval flags `--rerank hybrid|bm25|dense --reranker <model> --k 50`
- `src/askdocs/query.py`: `rewrite` (follow-up to standalone query, one model call), `decompose` (multi-part question to sub-questions, one model call), `pipeline` (rewrite, split, search and rerank each part, merge); `OpenRouterLlm` needs `OPENROUTER_API_KEY` in `.env` and caches calls in `.cache/llm.json` (`--no-cache` to skip). Eval flags `--rewrite --decompose`
- `src/askdocs/ui.py`: Streamlit app: sidebar lists the indexes plus New index (pick a folder, build with progress bar); each index page has an Overview tab (details, documents, sync, rebuild, delete) and a Chat tab (settings strip on top, pinned input, answers with cited sources, "How this was found"); `uv run streamlit run src/askdocs/ui.py`. `docview.py`: parsed text of a document with the cited passage highlighted (fallback view, and the view for csv and txt). `origview.py`: the original PDF pages (PyMuPDF, AGPL) or HTML/Markdown page with the passage highlighted. `db.py` also keeps the `indexes` table (folder, chunking and model of each index; `drop_index` removes one)
- `.streamlit/config.toml`: hides the Deploy button and the three-dot menu (`toolbarMode = "minimal"`; set `auto` to bring them back, e.g. to record a screencast)
- `tests/`: pytest; database tests skip when Postgres is down
- `corpus/tarang/`: invented Tarang Threads documents (committed), by folder: policies, sops, suppliers, meetings, sheets, web, hr, support, misc
- `corpus/_notes/company-facts.md`: names and numbers that keep the corpus consistent (not ingested)
- `data/wikipedia/`: Wikipedia snapshot (gitignored except `manifest.jsonl`: titles, revision ids, urls). `html/` raw download, `docs/` cleaned set (500 html, 500 pdf)
- `evals/cases_wikipedia.csv`: 27 Wikipedia questions (`scripts/build_cases_wikipedia.py`, slow: parses all pages for the absence checks)

## Local setup
```bash
cp .env.example .env
docker compose -f compose.dev.yml up -d --wait
uv sync
```
