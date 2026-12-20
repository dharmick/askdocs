import io
from pathlib import Path

from fpdf import FPDF

from askdocs.chunk import fixed, recursive
from askdocs.parse import parse
from askdocs.source import FolderSource

CORPUS = Path(__file__).resolve().parents[1] / "corpus" / "tarang"


def test_folder_source_lists_all_and_skips_notes():
    refs = FolderSource(CORPUS.parent).list()
    ids = {r.id for r in refs}
    assert "tarang/policies/shipping-policy.pdf" in ids
    assert not any("_notes" in i for i in ids)
    assert all(len(r.version) == 64 for r in refs)


def test_version_changes_with_content(tmp_path):
    (tmp_path / "a.md").write_text("one")
    v1 = FolderSource(tmp_path).list()[0].version
    (tmp_path / "a.md").write_text("two")
    assert FolderSource(tmp_path).list()[0].version != v1


def test_every_corpus_file_parses():
    src = FolderSource(CORPUS)
    for ref in src.list():
        assert parse(ref.id, src.read(ref.id)), ref.id


def test_markdown_keeps_heading():
    blocks = parse("x.md", b"# Title\nintro\n## Refunds\nwithin 5 days")
    assert [b.meta.get("heading") for b in blocks] == ["Title", "Refunds"]


def test_html_table_and_heading():
    blocks = parse("size-guide.html", (CORPUS / "web/size-guide.html").read_bytes())
    text = "\n".join(b.text for b in blocks)
    assert "M | 36 | 30 | 39" in text


def test_csv_rows_carry_headers():
    blocks = parse("p.csv", (CORPUS / "sheets/stock-snapshot-2026-11-02.csv").read_bytes())
    assert "sku: TT-KU-002; name: Mustard Chikankari Kurta; units_in_stock: 8" in blocks[0].text


def test_pdf_pages():
    pdf = FPDF()
    for t in ("page one text", "page two text"):
        pdf.add_page(); pdf.set_font("Helvetica", size=12); pdf.cell(text=t)
    blocks = parse("d.pdf", bytes(pdf.output()))
    assert [b.meta["page"] for b in blocks] == [1, 2] and "page two" in blocks[1].text


def test_chunkers_cover_text_and_respect_size():
    text = ("Sentence number one is here. " * 80).strip()
    blocks = parse("x.md", text.encode())
    for fn in (fixed, recursive):
        chunks = fn("x.md", blocks, size=300, overlap=50)
        assert len(chunks) > 3
        assert all(len(c.text) <= 300 for c in chunks)
        assert [c.ord for c in chunks] == list(range(len(chunks)))
    assert "".join(c.text for c in fixed("x", blocks, 300, 0)) == text


def test_recursive_prefers_paragraph_breaks():
    text = "A" * 200 + "\n\n" + "B" * 200
    chunks = recursive("x", parse("x.md", text.encode()), size=300, overlap=0)
    assert [set(c.text.strip()) for c in chunks] == [{"A"}, {"B"}]


def test_pdf_ligatures_are_normalised():
    b = parse("c.pdf", (CORPUS / "sops/courier-escalation-sop.pdf").read_bytes())
    assert "\ufb01" not in b[0].text and "file the claim" in b[0].text


def test_nul_bytes_removed():
    assert parse("a.md", b"ab\x00cd")[0].text == "abcd"


def test_hierarchical_children_are_small_and_carry_their_parent():
    from askdocs.chunk import hierarchical
    from askdocs.parse import Block
    from askdocs.retrieve import Hit, lift
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(12))
    kids = hierarchical("d", [Block(text, {})], 1000, 150)
    assert kids and all(len(k.text) <= 340 for k in kids)
    assert all(k.meta["parent"] and len(k.meta["parent"]) <= 1000 for k in kids)
    same_parent = [k for k in kids if k.meta["parent_ord"] == kids[0].meta["parent_ord"]]
    assert len(same_parent) > 1
    hits = [Hit("d", k.ord, k.text, k.meta, 1.0) for k in same_parent]
    up = lift(hits, 10)
    assert len(up) == 1 and up[0].text == kids[0].meta["parent"] and "parent" not in up[0].meta
