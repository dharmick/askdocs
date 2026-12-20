import hashlib, math
import pytest

from askdocs import db
from askdocs.ingest import build_index
from askdocs.retrieve import dense
from askdocs.source import FolderSource


class FakeEmbedder:
    """Bag-of-words hashed into 64 dims. Not smart, but texts sharing words land close, which is enough to test the pipeline."""
    dim = 64
    def _v(self, text):
        v = [0.0] * self.dim
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1
        return [x / n for x in v]
    def embed_documents(self, texts): return [self._v(t) for t in texts]
    def embed_query(self, text): return self._v(text)


@pytest.fixture(scope="module")
def conn():
    try:
        c = db.connect()
    except Exception as e:
        pytest.skip(f"no database: {e}")
    yield c
    c.execute("DROP TABLE IF EXISTS chunks_test_dense")


def test_build_and_search(conn, tmp_path):
    (tmp_path / "ship.md").write_text("# Shipping\nFree shipping on orders of Rs 999 and above.")
    (tmp_path / "leave.md").write_text("# Leave\nEighteen paid leave days every year for employees.")
    (tmp_path / "pic.png").write_bytes(b"x")
    rep = build_index(conn, FolderSource(tmp_path), "test_dense", "recursive", FakeEmbedder())
    assert rep["chunks"] == 2 and rep["skipped"] == ["pic.png"]
    hits = dense(conn, FakeEmbedder(), "free shipping orders", "test_dense", k=2)
    assert hits[0].doc_id == "ship.md" and hits[0].score > hits[1].score


def test_bad_index_name_rejected():
    with pytest.raises(ValueError):
        db.table("x; DROP TABLE y")
