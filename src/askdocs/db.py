"""Postgres connection and the tables. One chunks table per index (chunking variant), named chunks_<index>,
so each variant has its own vector index and nothing needs filtering by index name."""
import os
import re

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()
DEFAULT_URL = "postgresql://askdocs:askdocs@127.0.0.1:5435/askdocs"


def connect() -> psycopg.Connection:
    conn = psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_URL), autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def table(index: str) -> str:
    if not re.fullmatch(r"[a-z0-9_]+", index):
        raise ValueError(f"bad index name {index!r}: use a-z, 0-9, _")
    return f"chunks_{index}"


def docs_table(index: str) -> str:
    """One row per indexed document: its version when it was indexed. Sync compares this with the source."""
    return f"docs_{table(index).removeprefix('chunks_')}"


def create_docs_table(conn, index: str, drop: bool = False) -> None:
    d = docs_table(index)
    if drop:
        conn.execute(f"DROP TABLE IF EXISTS {d}")
    conn.execute(f"""CREATE TABLE IF NOT EXISTS {d} (
        doc_id text PRIMARY KEY, version text NOT NULL, chunks int NOT NULL, synced_at timestamptz NOT NULL DEFAULT now())""")


def create_index_table(conn, index: str, dim: int) -> None:
    create_docs_table(conn, index, drop=True)
    t = table(index)
    conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.execute(f"""CREATE TABLE {t} (
        id bigserial PRIMARY KEY, doc_id text NOT NULL, ord int NOT NULL,
        text text NOT NULL, meta jsonb NOT NULL DEFAULT '{{}}', embedding vector({dim}) NOT NULL)""")
    conn.execute(f"CREATE INDEX ON {t} USING hnsw (embedding vector_cosine_ops)")
    conn.execute(f"CREATE INDEX ON {t} (doc_id)")


def create_registry(conn) -> None:
    """One row per index: where its documents came from and how it was built, so the UI can sync, show and open them."""
    conn.execute("""CREATE TABLE IF NOT EXISTS indexes (
        name text PRIMARY KEY, folder text NOT NULL, chunker text NOT NULL, size int NOT NULL, overlap int NOT NULL,
        model text NOT NULL, dim int NOT NULL, created_at timestamptz NOT NULL DEFAULT now())""")


def register_index(conn, name: str, folder: str, chunker: str, size: int = 1000, overlap: int = 150,
                   model: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
    create_registry(conn)
    table(name)  # validates the name
    conn.execute("""INSERT INTO indexes (name, folder, chunker, size, overlap, model, dim) VALUES (%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (name) DO UPDATE SET folder = EXCLUDED.folder, chunker = EXCLUDED.chunker, size = EXCLUDED.size,
        overlap = EXCLUDED.overlap, model = EXCLUDED.model, dim = EXCLUDED.dim, created_at = now()""",
                 (name, folder, chunker, size, overlap, model, dim))


def list_indexes(conn) -> list[dict]:
    """Registered indexes with their document count, chunk count and last sync time (None if the tables are gone)."""
    create_registry(conn)
    out = []
    for name, folder, chunker, size, overlap, model, dim in conn.execute(
            "SELECT name, folder, chunker, size, overlap, model, dim FROM indexes ORDER BY created_at, name").fetchall():
        try:
            docs, chunks, last = conn.execute(
                f"SELECT count(*), coalesce(sum(chunks), 0), max(synced_at) FROM {docs_table(name)}").fetchone()
        except Exception:
            continue  # table dropped by hand: leave it out
        out.append({"name": name, "folder": folder, "chunker": chunker, "size": size, "overlap": overlap, "model": model,
                    "dim": dim, "documents": docs, "chunks": int(chunks), "last_synced": last})
    return out


def drop_index(conn, name: str) -> None:
    """Remove an index: its chunk table, its document-version table and its registry row. The source documents are not touched."""
    conn.execute(f"DROP TABLE IF EXISTS {table(name)}")
    conn.execute(f"DROP TABLE IF EXISTS {docs_table(name)}")
    conn.execute("DELETE FROM indexes WHERE name = %s", (name,))
