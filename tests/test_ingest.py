import io
from pathlib import Path

from docx import Document
from fpdf import FPDF
from openpyxl import Workbook

from askdocs.chunk import fixed, recursive
from askdocs.parse import parse
from askdocs.source import FolderSource

CORPUS = Path(__file__).resolve().parents[1] / "corpus" / "tarang"


def test_folder_source_lists_all_and_skips_notes():
    refs = FolderSource(CORPUS.parent).list()
    ids = {r.id for r in refs}
    assert "tarang/policies/shipping-policy.md" in ids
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


def test_xlsx_sheet_name_and_headers():
    wb = Workbook(); ws = wb.active; ws.title = "Stock"
    ws.append(["sku", "units"]); ws.append(["TT-1", 5])
    buf = io.BytesIO(); wb.save(buf)
    b = parse("s.xlsx", buf.getvalue())[0]
    assert b.meta["sheet"] == "Stock" and "sku: TT-1; units: 5" in b.text


def test_docx_headings_and_tables():
    d = Document(); d.add_heading("Returns", 1); d.add_paragraph("10 days.")
    t = d.add_table(rows=1, cols=2); t.rows[0].cells[0].text = "a"; t.rows[0].cells[1].text = "b"
    buf = io.BytesIO(); d.save(buf)
    b = parse("r.docx", buf.getvalue())[0]
    assert b.meta["heading"] == "Returns" and "10 days." in b.text and "a | b" in b.text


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
