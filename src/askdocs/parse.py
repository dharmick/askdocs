"""Turn file bytes into text blocks with metadata (page, sheet, section heading).

One Block is a run of text under one heading, one PDF page, one spreadsheet sheet or one HTML section.
Chunkers work on Blocks so every chunk keeps its metadata.
"""
import csv
import io
import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup


@dataclass
class Block:
    text: str
    meta: dict = field(default_factory=dict)  # heading, page, sheet


def parse(name: str, data: bytes) -> list[Block]:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    fn = PARSERS.get(ext)
    if fn is None:
        raise ValueError(f"no parser for .{ext}: {name}")
    return [b for b in fn(data) if b.text.strip()]


def _md(data: bytes) -> list[Block]:
    blocks, heading, buf = [], None, []
    def flush():
        if buf: blocks.append(Block("\n".join(buf).strip(), {"heading": heading} if heading else {}))
        buf.clear()
    for line in data.decode("utf-8", "replace").splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush(); heading = m.group(2).strip()
            buf.append(line)  # keep the heading line in the text so search can match it
        else:
            buf.append(line)
    flush()
    return blocks


def _html(data: bytes) -> list[Block]:
    soup = BeautifulSoup(data, "lxml")
    for t in soup(["script", "style", "nav", "footer", "sup", "table.navbox"]):
        t.decompose()
    root = soup.find("body") or soup
    blocks, heading, buf = [], None, []
    def flush():
        txt = "\n".join(x for x in buf if x).strip()
        if txt: blocks.append(Block(txt, {"heading": heading} if heading else {}))
        buf.clear()
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "table", "pre"]):
        if el.name == "li" and el.find_parent(["table"]): continue
        if el.name == "p" and el.find_parent(["table", "li"]): continue
        if el.name in {"h1", "h2", "h3", "h4"}:
            flush(); heading = el.get_text(" ", strip=True); buf.append(heading)
        elif el.name == "table":
            for tr in el.find_all("tr"):
                buf.append(" | ".join(c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])))
        else:
            buf.append(el.get_text(" ", strip=True))
    flush()
    return blocks


def _csv(data: bytes) -> list[Block]:
    rows = list(csv.reader(io.StringIO(data.decode("utf-8", "replace"))))
    return _rows_to_blocks(rows, {})


def _rows_to_blocks(rows: list[list], meta: dict, per_block: int = 20) -> list[Block]:
    """Spreadsheet rows become 'header: value' lines, so a row still makes sense when cut out alone."""
    if not rows: return []
    head, body = [str(c) for c in rows[0]], rows[1:]
    lines = ["; ".join(f"{h}: {v}" for h, v in zip(head, r) if str(v) != "") for r in body]
    return [Block("\n".join(lines[i:i + per_block]), dict(meta)) for i in range(0, len(lines), per_block)]


def _xlsx(data: bytes) -> list[Block]:
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        rows = [["" if c is None else c for c in r] for r in ws.iter_rows(values_only=True)]
        out += _rows_to_blocks(rows, {"sheet": ws.title})
    return out


def _docx(data: bytes) -> list[Block]:
    from docx import Document
    doc = Document(io.BytesIO(data))
    blocks, heading, buf = [], None, []
    def flush():
        if buf: blocks.append(Block("\n".join(buf).strip(), {"heading": heading} if heading else {}))
        buf.clear()
    for p in doc.paragraphs:
        if p.style.name.lower().startswith("heading"):
            flush(); heading = p.text.strip()
        if p.text.strip(): buf.append(p.text)
    for t in doc.tables:
        for row in t.rows: buf.append(" | ".join(c.text.strip() for c in row.cells))
    flush()
    return blocks


def _pdf(data: bytes) -> list[Block]:
    from pypdf import PdfReader
    return [Block(page.extract_text() or "", {"page": i}) for i, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1)]


PARSERS = {"md": _md, "txt": _md, "html": _html, "htm": _html, "csv": _csv, "xlsx": _xlsx, "docx": _docx, "pdf": _pdf}
