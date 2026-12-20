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
