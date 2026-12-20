"""Build one index from the Tarang corpus. Example:
    uv run python scripts/build_index.py --chunker fixed --index tarang_fixed_bge_small
Index names are the corpus plus the chunking variant plus the embedding model (letters, digits, underscore)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from askdocs import db
from askdocs.embed import FastEmbedder
from askdocs.ingest import build_index
from askdocs.source import FolderSource

ap = argparse.ArgumentParser()
ap.add_argument("--chunker", required=True); ap.add_argument("--index", required=True)
ap.add_argument("--model", default="BAAI/bge-small-en-v1.5"); ap.add_argument("--dim", type=int, default=384)
ap.add_argument("--size", type=int, default=1000); ap.add_argument("--overlap", type=int, default=150)
a = ap.parse_args()
# doc ids are paths inside corpus/tarang, the same names the eval cases use
src = FolderSource(Path(__file__).resolve().parents[1] / "corpus" / "tarang")
print(build_index(db.connect(), src, a.index, a.chunker, FastEmbedder(a.model, a.dim), a.size, a.overlap))
