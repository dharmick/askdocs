# askdocs

RAG over company documents with measured quality. Scope and decisions: `~/Desktop/dharmik-os/strategy/demos/askdocs/scope.md`. Build order and log: `build-plan.md` in the same folder.

## Map
- `pyproject.toml`: uv project (Python 3.12), package in `src/askdocs/`
- `compose.dev.yml`: local Postgres with pgvector on `127.0.0.1:5435`
- `.env.example`: variable names only
- `evals/`: `cases.csv` (questions and right answers) and `results/` (one file per run)
- `corpus/tarang/`: invented Tarang Threads documents (committed), by folder: policies, sops, suppliers, meetings, sheets, web, hr, support, misc
- `corpus/_notes/company-facts.md`: names and numbers that keep the corpus consistent (not ingested)
- `data/`: Wikipedia snapshot (gitignored, rebuilt by script)

## Local setup
```bash
cp .env.example .env
docker compose -f compose.dev.yml up -d --wait
uv sync
```
