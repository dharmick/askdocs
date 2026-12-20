"""Show the original file with the cited passage highlighted: PDF pages drawn with the passage marked (PyMuPDF), HTML and
Markdown pages with the passage wrapped in <mark>. Each function returns None when it cannot find the passage, and the UI then
falls back to the parsed-text view (docview.py), which always finds it.

PyMuPDF is licensed under AGPL: fine for a demo, check the license before shipping this inside a client product.
"""
import base64
import re

import markdown as md_lib
import pymupdf
from bs4 import BeautifulSoup, NavigableString

MAX_PAGES = 12  # a longer PDF shows only the pages around the passage
INLINE = {"a", "b", "i", "em", "strong", "span", "code", "u", "sub", "sup", "mark", "small", "abbr", "cite", "q", "s"}
STYLE = "<style>mark{background:#ffe066;padding:0 1px}</style>"
SCROLL = "<script>var h=document.getElementById('hit');if(h)h.scrollIntoView({block:'center'});</script>"
MD_STYLE = ("<style>body{font-family:system-ui,sans-serif;max-width:46rem;margin:1rem auto;padding:0 1rem;line-height:1.5}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px}pre{background:#f4f4f4;padding:8px;overflow:auto}</style>")


# ---- PDF -------------------------------------------------------------------------------------
def _merge(rects: list) -> list:
    """Merge overlapping boxes so overlapping search windows do not highlight twice."""
    out = []
    for r in sorted(rects, key=lambda r: (round(r.y0), r.x0)):
        for i, o in enumerate(out):
            if o.intersects(r):
                out[i] = o | r
                break
        else:
            out.append(pymupdf.Rect(r))
    return out


def pdf_view(data: bytes, chunk: str, page: int | None = None) -> tuple[str, str] | None:
    """(html, note) with the PDF pages as images and the passage highlighted, or None if no part of it was found.
    The passage is searched as short runs of words, because a PDF stores text in pieces (line breaks, hyphens)."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    n = len(doc)
    cand = [p for p in ([page - 1, page] if page else range(n)) if 0 <= p < n]
    words = chunk.split()
    runs = [" ".join(words[i:i + 5]) for i in range(0, max(len(words) - 4, 1), 3)]
    hits: dict[int, list] = {}
    for p in cand:
        found = [r for run in runs for r in doc[p].search_for(run)]
        if found:
            hits[p] = _merge(found)
    if not hits:
        return None
    lo, hi = min(hits), max(hits)
    pages = list(range(n)) if n <= MAX_PAGES else list(range(max(lo - 2, 0), min(hi + 3, n)))
    imgs = []
    for p in pages:
        for r in hits.get(p, []):
            doc[p].draw_rect(r, color=None, fill=(1, 0.88, 0.2), fill_opacity=0.45)
        jpg = doc[p].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).tobytes("jpeg", jpg_quality=80)
        ident = ' id="hit"' if p == lo else ""
        imgs.append(f'<img{ident} src="data:image/jpeg;base64,{base64.b64encode(jpg).decode()}" '
                    f'style="width:100%;display:block;margin:0 0 10px;box-shadow:0 0 4px #888">')
    html = f'<body style="margin:0;background:#ddd;padding:8px">{"".join(imgs)}{SCROLL}</body>'
    note = f"Highlighted on page {lo + 1}" + (f" to {hi + 1}" if hi != lo else "")
    if len(pages) < n:
        note += f". Showing pages {pages[0] + 1} to {pages[-1] + 1} of {n}"
    return html, note


# ---- HTML and Markdown -----------------------------------------------------------------------
def sanitize(soup: BeautifulSoup) -> BeautifulSoup:
    """No scripts, frames or event handlers: the iframe shares the page's origin and the folder's files are not trusted."""
    for t in soup(["script", "iframe", "object", "embed", "base"]):
        t.decompose()
    for t in soup.find_all(True):
        for a in [a for a in t.attrs if a.lower().startswith("on")]:
            del t.attrs[a]
    return soup


def _mark(soup: BeautifulSoup, chunk: str) -> bool:
    nodes = [n for n in soup.find_all(string=True)
             if type(n) is NavigableString and n.parent.name not in ("script", "style", "head", "title")]
    text, spans, prev = "", [], None
    for n in nodes:
        if prev is not None and not (prev.parent.name in INLINE and n.parent.name in INLINE):
            text += "\n"
        spans.append((len(text), len(text) + len(n), n))
        text += str(n)
        prev = n

    def find(fragment: str):
        w = re.findall(r"\w+", fragment)
        return re.search(r"\W+".join(map(re.escape, w)), text, re.I) if len(w) >= 3 else None

    m = find(chunk)
    matches = [m] if m else [x for x in (find(line) for line in chunk.splitlines() if len(line.split()) >= 4) if x]
    if not matches:
        return False
    per_node: dict = {}
    for m in matches:
        for start, end, n in spans:
            a, b = max(m.start(), start), min(m.end(), end)
            if a < b:
                per_node.setdefault(n, []).append((a - start, b - start))
    first = True
    for n, ranges in per_node.items():
        s, pieces, pos = str(n), [], 0
        for a, b in sorted(ranges):
            if a < pos:
                continue
            pieces.append(NavigableString(s[pos:a]))
            mk = soup.new_tag("mark")
            if first:
                mk["id"], first = "hit", False
            mk.string = s[a:b]
            pieces.append(mk)
            pos = b
        pieces.append(NavigableString(s[pos:]))
        n.replace_with(*pieces)
    return True


def html_view(data: bytes, chunk: str, markdown: bool = False) -> str | None:
    """Full page HTML of the original file (HTML, or Markdown rendered) with the passage marked, or None if not found."""
    if markdown:
        body = md_lib.markdown(data.decode("utf-8", "replace"), extensions=["tables", "fenced_code"])
        soup = BeautifulSoup(f"<html><head></head><body>{body}</body></html>", "lxml")
    else:
        soup = BeautifulSoup(data, "lxml")
    sanitize(soup)
    if not _mark(soup, chunk):
        return None
    return str(soup) + STYLE + (MD_STYLE if markdown else "") + SCROLL
