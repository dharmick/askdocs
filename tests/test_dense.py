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


def test_bm25_finds_exact_code_and_rrf_merges():
    from askdocs.retrieve import BM25, Hit, rrf
    rows = [("a", 0, "sku TT-KU-002 mustard kurta stock 8", {}), ("b", 0, "sku TT-KU-004 rose kurta stock 0", {}),
            ("c", 0, "paid leave eighteen days", {})]
    top = BM25(rows).search("TT-KU-002 stock", 3)
    assert top[0].doc_id == "a" and all(h.doc_id != "c" or h.score == 0 for h in top[1:])
    h = lambda d: Hit(d, 0, "", {}, 0)
    assert [x.doc_id for x in rrf([[h("x"), h("y")], [h("y"), h("z")]], 3)] == ["y", "x", "z"]


def test_rewrite_and_decompose_with_a_fake_model():
    from askdocs.query import decompose, rewrite
    calls = []

    def llm(system, user):
        calls.append(user)
        return '```json\n["What is the Bagru lead time?", "What is the Chanderi price lock?"]\n```' if "split" in system or "sub-questions" in system else '"What is the price lock at Chanderi?"'

    assert rewrite(llm, "and the price lock?", "") == "and the price lock?" and not calls  # no history, no call
    assert rewrite(llm, "and the price lock?", "Q: payment terms with Chanderi? A: 50% advance") == "What is the price lock at Chanderi?"
    assert decompose(llm, "Compare lead times and price locks")[1] == "What is the Chanderi price lock?"
    assert decompose(lambda s, u: "not json", "Plain question") == ["Plain question"]


def test_interleave_takes_best_of_each_list_and_skips_repeats():
    from askdocs.query import interleave
    from askdocs.retrieve import Hit
    h = lambda d: Hit(d, 0, "", {}, 1.0)
    out = interleave([[h("a"), h("b")], [h("c"), h("a")], [h("g")]], 10)
    assert [x.doc_id for x in out] == ["a", "c", "g", "b"]


def test_answer_parses_citations_and_refusal():
    from askdocs.answer import REFUSAL, answer, format_sources
    from askdocs.retrieve import Hit
    hits = [Hit("a.md", 0, "COD fee: Rs 50", {"heading": "COD"}, 1.0), Hit("b.pdf", 0, "Free from Rs 999", {"page": 2}, 0.9)]
    assert "[2] b.pdf (page 2)" in format_sources(hits)
    r = answer(lambda s, u: "The fee is Rs 50 [1] and shipping is free from Rs 999 [2][9].", "q", hits)
    assert r["cited"] == [0, 1] and not r["refused"]  # [9] is not a source, ignored
    assert answer(lambda s, u: REFUSAL, "q", hits)["refused"]
