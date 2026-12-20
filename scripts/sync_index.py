"""Bring an existing index up to date with its folder, re-embedding only what changed. Examples:
    uv run python scripts/sync_index.py --corpus both --chunker recursive --index both_recursive_bge_small --dry-run
    uv run python scripts/sync_index.py --corpus both --chunker recursive --index both_recursive_bge_small
    uv run python scripts/sync_index.py --corpus both --chunker recursive --index both_recursive_bge_small --adopt   # once, for an index built before sync existed
Use the same --chunker, --size, --overlap and --model the index was built with."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from askdocs import db
from askdocs.embed import FastEmbedder
from askdocs.source import FolderSource, MultiSource
from askdocs.sync import adopt, sync_index

ap = argparse.ArgumentParser()
ap.add_argument("--chunker", required=True); ap.add_argument("--index", required=True)
ap.add_argument("--model", default="BAAI/bge-small-en-v1.5"); ap.add_argument("--dim", type=int, default=384)
ap.add_argument("--corpus", default="tarang", choices=["tarang", "wikipedia", "both"])
ap.add_argument("--size", type=int, default=1000); ap.add_argument("--overlap", type=int, default=150)
ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--adopt", action="store_true")
a = ap.parse_args()
root = Path(__file__).resolve().parents[1]
tarang, wiki = FolderSource(root / "corpus" / "tarang"), FolderSource(root / "data" / "wikipedia" / "docs")
src = {"tarang": tarang, "wikipedia": wiki, "both": MultiSource({"tarang": tarang, "wikipedia": wiki})}[a.corpus]
conn = db.connect()
if a.adopt:
    print("recorded versions for", adopt(conn, src, a.index), "documents")
r = sync_index(conn, src, a.index, a.chunker, FastEmbedder(a.model, a.dim), a.size, a.overlap, dry_run=a.dry_run)
print(json.dumps({k: (v if not isinstance(v, list) or len(v) <= 10 else f"{len(v)} documents") for k, v in r.items()}, indent=1))
