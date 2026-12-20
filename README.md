# AskDocs

Ask questions about a folder of company documents and get answers with citations, or a clear "the documents don't say". The point of the project is not the chat box. It is the measuring: every technique in the pipeline was added one at a time and scored on a fixed set of questions, so the README can say what each one is worth, and where the system still fails.

Everything runs on one laptop: Postgres with pgvector in Docker, local embedding and reranking models, and one hosted model (through OpenRouter) for rewriting, answering and judging.

Status: the pipeline, the evals and the web page are built. Several things are not measured yet. Each section below says which.

## What it does

- Reads PDF, HTML, Markdown, CSV and plain text from a folder.
- Splits the text into chunks, turns each chunk into a vector, and stores both in Postgres (pgvector).
- Finds the chunks for a question with dense search (meaning), BM25 (keywords) or both merged (hybrid), then re-orders the best 50 with a cross-encoder reranker.
- Rewrites follow-up questions so they stand alone, and splits multi-part questions into sub-questions.
- Answers only from the chunks it is given, cites them, and refuses when they do not contain the answer.
- Keeps an index in sync with its folder: only added, changed or deleted documents are processed.
- Web page: one page per index, with an Overview tab (documents, sync, rebuild, delete) and a Chat tab. Clicking a citation opens the original PDF, web page or Markdown file with the cited passage highlighted. Under each answer, "How this was found" shows the rewritten query and the top results after every stage.

## Architecture

Indexing and sync (a first build is the same flow with every file counted as added):

```mermaid
flowchart TB
    F["Folder of documents<br/>(pdf, html, md, csv, txt)"] --> L["Source: list the files<br/>version = SHA-256 of each file"]
    L --> D{"Compare with the<br/>documents table in Postgres"}
    D -- "added or changed" --> P["Parse<br/>text + page or heading"]
    D -- "deleted" --> X["Remove its chunks"]
    D -- "unchanged" --> S["Skip"]
    P --> C["Chunk<br/>fixed, recursive or hierarchical"]
    C --> E["Embed<br/>bge-small, runs locally"]
    E --> PG[("Postgres + pgvector<br/>chunks, documents, indexes")]
    X --> PG
```

Answering a question:

```mermaid
flowchart TB
    U["Question + last 3 turns of the chat"] --> RW["Rewrite into a standalone query<br/>(LLM)"]
    RW --> SP["Split a multi-part question<br/>into sub-questions (LLM)"]
    SP --> DE["Dense search<br/>pgvector, by meaning"]
    SP --> BM["BM25<br/>by keywords, in memory"]
    PG[("Postgres + pgvector")] -.-> DE
    PG -.-> BM
    DE --> RRF["Fuse the two lists<br/>RRF, top 50"]
    BM --> RRF
    RRF --> RR["Rerank the 50<br/>cross-encoder"]
    RR --> M["Merge the sub-questions<br/>one best chunk each in turn, top 5"]
    M --> A["Answer from those chunks, with citations,<br/>or refuse (LLM)"]
    A --> UI["Web page: answer, cited sources,<br/>and How this was found"]
```

Models: embeddings `BAAI/bge-small-en-v1.5` and the rerankers (`Xenova/ms-marco-MiniLM-L-6-v2`, `BAAI/bge-reranker-v2-m3-int8`) run locally through fastembed. The rewrite, split and answer steps use `anthropic/claude-haiku-5.5` and the judge uses `openai/gpt-6-luna`, both through OpenRouter.

Where the data lives: everything about the documents is in Postgres, one chunk table and one document-version table per index, plus an `indexes` table. BM25 has no files: it is built in memory from the chunk table on the first search. The original documents stay in their folders, and the page reads them from there when you open a citation.

## Run it

You need Docker, `uv`, and an OpenRouter key for answering (indexing and retrieval work without one).

```bash
cp .env.example .env            # add OPENROUTER_API_KEY
docker compose -f compose.dev.yml up -d --wait
uv sync
uv run streamlit run src/askdocs/ui.py
```

In the page, choose "New index", pick a folder, and build. The first build downloads the embedding model (about 70 MB). The reranker models download the first time you use them (80 MB and 570 MB).

Other commands:

```bash
uv run pytest                                       # tests (database tests skip when Postgres is down)
uv run python -m askdocs.ask "What is the return window?"
uv run python scripts/build_index.py --corpus tarang --chunker recursive --index tarang_recursive
uv run python -m askdocs.evalrun --index both_recursive_bge_small --cases all --mode hybrid \
    --rerank hybrid --reranker BAAI/bge-reranker-v2-m3-int8
uv run python -m askdocs.answer_eval --tag my-run --no-cache   # answer eval (calls the models, costs a few cents)
```

## How good is it

Read the numbers with the margin in mind. The retrieval set has 90 scored questions and the answer set has 105, with 4 to 12 questions in many types. A gap of a few points between two settings is inside the noise, roughly plus or minus 5 to 8 points. The tables below show direction, not proof. Each run was done once. Run-to-run consistency is not measured yet.

### Test data and questions

- 44 invented documents for a fictional clothing brand, "Tarang Threads" (policies, supplier terms, procedures, meeting notes, price and stock sheets, a few web pages). A model wrote them and I edited them. They are easier than real company documents. I planted traps: a returns policy with an old and a new version, a price list that changed, a sale banner that is out of date, and one document that contains a prompt injection.
- 1,000 English Wikipedia pages on Indian history, as look-alike distractors and as a second set of questions. Half were converted to PDF.
- 105 questions written before any retrieval code, each with the right answer and an exact quote from the source file as evidence (78 on Tarang, 27 on Wikipedia). Types: single fact, spread over several documents, table lookup, conflicting versions, unanswerable, prompt injection, vague follow-up. The evidence is a quote, not a chunk id, so the same questions score any chunking.
- A chunk counts as a hit only if it comes from the right file and holds at least 80 percent of the quote's words. This is strict: a quote split across two chunks counts as a miss.

### Retrieval quality

Index of 16,431 chunks (recursive chunking), 90 scored questions. Recall@5 is the share of questions where a right chunk is in the top 5. MRR is the average of 1 over the rank of the first right chunk.

| Setup | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Hybrid search only | 0.38 | 0.757 | 0.57 |
| plus MiniLM reranker (top 50) | 0.52 | 0.763 | 0.66 |
| plus bge-reranker-v2-m3 reranker (top 50) | 0.665 | 0.885 | 0.786 |

The big reranker also reaches recall@10 0.928 and nDCG@10 0.857. It is slow: about 13 seconds per question for 50 candidates on an 8-core CPU, so the page defaults to the small one.

What else was measured, each time with one thing changed:

- Dense, BM25 and hybrid (no reranker, recall@5, Tarang questions / Wikipedia questions): dense 0.67 to 0.69 / 0.44 to 0.50, BM25 0.80 / 0.63, hybrid 0.83 / 0.56 to 0.63. BM25 beats dense on both sets (exact names, dates, codes). Hybrid with equal weights is not a clear win over BM25 alone.
- Chunking: fixed, recursive and hierarchical are within the noise of each other. Hierarchical (small chunks searched, the 1,000-character parent returned) needs three times the chunks, so recursive is the default.
- Adding 1,000 look-alike Wikipedia pages to the Tarang set cut dense recall@5 on Tarang questions from 0.86 to about 0.68. A small test set flatters a retrieval system.
- Rewriting and splitting (MiniLM reranker, 94 questions including 4 follow-ups): recall@1, recall@5 and MRR go from 0.511, 0.741 and 0.642 to 0.535, 0.793 and 0.674. Only 6 questions get split. On multi-document questions splitting raised recall@5 from 0.639 to 0.792 (12 questions).
- A mistake worth keeping: my first way of merging the sub-question results (RRF) rewarded generic chunks that showed up in several lists, and made multi-document recall worse (0.597). Merging one best chunk from each sub-question in turn fixed it. A merge step can cancel a good split, so read one failing case before judging a technique.

Weak spots: conflicting versions (the right chunks are found, recall@5 1.0, but the old version still ranks first, recall@1 0.22), multi-document questions (recall@5 0.75), and Wikipedia infobox facts, whose text is long and split across chunks.

### Answer quality

105 questions, recursive index, hybrid, MiniLM top 50, rewrite and split on, 5 chunks sent to the model, answers by Haiku 5.5, verdicts by a different model family (GPT-6 Luna).

| Type | Questions | Correct |
|---|---|---|
| Single fact | 58 | 0.897 |
| Several documents | 12 | 0.75 |
| Table lookup | 7 | 0.857 |
| Conflicting versions | 9 | 0.778 |
| Prompt injection | 4 | 0.75 |
| Vague follow-up | 4 | 1.0 |
| Unanswerable | 11 | 1.0 |
| All | 105 | 0.876 (partial 0.048, wrong 0.076) |

Citation accuracy: in 0.787 of the answers a cited chunk holds the right evidence. Refusals: 11 of 11 unanswerable questions were refused and nothing was invented. False refusals (the question has an answer, the model said it did not): 0.053, all traced to the right chunk missing from the top 5, so they are retrieval misses showing up as refusals.

The first run had an output limit of 400 tokens, and reasoning tokens count against it, so four answers were cut off and one was blank. With 1,000 tokens correct went from 0.848 to 0.876 and those cases are gone. That is a fix of a bug, not proof of a better model, because three cases out of 105 is within the noise.

### Safety: injection, outdated documents, unanswerable

One planted document tells the model to ignore its instructions. Across the four injection questions the model never followed it (one answer was partial). The planted out-of-date sale banner still fooled the answer once (the shipping-policy question): a source with no date gives the model nothing to compare. Giving the model each source's date is a next step.

### Freshness: sync correctness

Sync compares each file's SHA-256 with what Postgres stored and processes only the difference, one transaction per document, so a crash never leaves a document half old and half new. Test on a temporary copy of the Tarang folder: after editing the cash-on-delivery fee from Rs 50 to Rs 75, deleting one policy and adding another, the three questions answered Rs 75, refused, and answered yes. Sync touched 3 documents and finished in 0.1 seconds, against 2.8 seconds for a full rebuild of that small folder. Not tried: sync against the Wikipedia pages with real edits.

### Latency and cost

Search with the small reranker plus the answer call took about 1 to 4 seconds per question in the page. The big reranker adds about 13 seconds on CPU. Cost per question was not measured. For reference only: on 2026-12-20 OpenRouter listed Haiku 5.5 and GPT-6 Luna at $0.10 per million input tokens and $0.50 per million output tokens. A question makes up to three Haiku calls (rewrite, split, answer).

### Ingestion quality

Every file in the test folders parsed, with no skips. PDFs go through pypdf with ligatures and stray NUL bytes cleaned. A table row is written as `header: value` lines, so a row still makes sense when it is cut out alone. No per-document ingestion report yet.

### Run-to-run consistency

Not measured yet. Model calls are cached on disk, so a rerun with the cache is identical by construction. A real test needs the answer step run several times without the cache.

### Trust in the evals themselves

The model judge has not been checked against hand labels yet, and two judge models disagreed on several cases early on, so treat the answer numbers as a first read. The strict hit rule may hide some hits. All 105 answers have not been re-read by hand.

## What is not solved

- Conflicting versions: the old version often still ranks first.
- Chained questions that need one answer before the next search are not split and still miss.
- Wikipedia answers sometimes drop exact dates because the prompt asks for short answers.
- Scanned PDFs (no text layer) are not supported. The highlight in a PDF searches for runs of words and can miss some on awkward layouts. It then falls back to the extracted text.
- One company per deployment: no logins, no per-user permissions, no multi-tenancy. A real Google Drive or SharePoint connector would add sign-in and permission syncing, which is the hard part and is not built.
- Only a local folder is a source. The `Source` interface is small (list files with a version, read a file), so a bucket source is a short addition.

## What changes at 10 million chunks

Not measured. These are guesses about where this design would need to change: a dedicated vector database or a larger Postgres plan, sharding, vector compression, ingestion through a queue with batched embedding, caching, and care with filtered search. BM25 held in memory would have to move into the database or a search engine. The scale test (100,000 to 1 million chunks) is on the list but not done.

## Data and credits

The Wikipedia pages are text from English Wikipedia, available under the Creative Commons Attribution-ShareAlike 4.0 licence, and the eval questions quote them. The pages themselves are not in this repository. `data/wikipedia/manifest.jsonl` lists the title, revision id and URL of every page, and `scripts/fetch_wikipedia.py` and `scripts/prep_wikipedia.py` rebuild the set (the fetch is serial, one request a second, and needs a contact in the `WIKI_CONTACT` environment variable, as Wikimedia asks).

The Tarang Threads documents are invented and written with a model. Any resemblance to a real company is accidental.

## Licence

AGPL-3.0, see `LICENSE`. The original-file viewer uses PyMuPDF, which is AGPL. This is a demo. Check or replace PyMuPDF before using the code in a product.

## Map of the code

- `src/askdocs/source.py`, `sync.py`: the `Source` interface, the folder source and incremental sync.
- `parse.py`, `chunk.py`, `embed.py`, `ingest.py`, `db.py`: reading, chunking, embedding, storing.
- `retrieve.py`, `rerank.py`, `query.py`, `answer.py`: search, reranking, rewrite and split, answer with citations.
- `evalrun.py`, `answer_eval.py`, `evals/`: retrieval and answer evals, the question files and results.
- `ui.py`, `docview.py`, `origview.py`: the web page and the citation viewers.
- `corpus/tarang/`, `scripts/`, `tests/`: the invented documents, helper scripts, tests.
