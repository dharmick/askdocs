# askdocs

RAG over company documents with measured quality. Scope and decisions: `~/Desktop/dharmik-os/strategy/demos/askdocs/scope.md`. Build order and log: `build-plan.md` in the same folder.

## Map
- `pyproject.toml`: uv project (Python 3.12), package in `src/askdocs/`
- `compose.dev.yml`: local Postgres with pgvector on `127.0.0.1:5435`
- `.env.example`: variable names only
- `evals/cases_tarang.csv`: 78 Tarang questions with right answers and evidence quotes (made by `scripts/build_cases_tarang.py`, which also checks every quote exists in its file). Wikipedia cases and the sync case come later. `evals/results/`: one file per run
- `scripts/`: `build_cases_tarang.py` (eval cases), `convert_tarang_pdf.py` (12 Tarang .md files become real PDFs via headless Chrome), `fetch_wikipedia.py` (needs `WIKI_CONTACT` env var; polite, serial, resumable)
- `src/askdocs/source.py`: `Source` interface (`list` with id and version, `read`), `FolderSource` (version is SHA-256)
- `src/askdocs/parse.py`: md/txt, html, csv, pdf into `Block`s with heading or page (docx and xlsx dropped on purpose)
- `src/askdocs/chunk.py`: `fixed` and `recursive` chunkers (sizes in characters)
- `src/askdocs/db.py`: connection, one `chunks_<index>` table per chunking variant (pgvector, HNSW cosine)
- `src/askdocs/embed.py`: `Embedder` interface; `FastEmbedder` = local bge-small (model download needed once)
- `src/askdocs/ingest.py`: `build_index` (parse, chunk, embed, store; full rebuild)
- `src/askdocs/retrieve.py`: `dense`, own `BM25`, `rrf` and `hybrid` search; `MODES` maps names to them (rerank next)
- `tests/`: pytest; database tests skip when Postgres is down
- `corpus/tarang/`: invented Tarang Threads documents (committed), by folder: policies, sops, suppliers, meetings, sheets, web, hr, support, misc
- `corpus/_notes/company-facts.md`: names and numbers that keep the corpus consistent (not ingested)
- `data/`: Wikipedia snapshot (gitignored, rebuilt by script)

## Local setup
```bash
cp .env.example .env
docker compose -f compose.dev.yml up -d --wait
uv sync
```
