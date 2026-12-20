"""Show a whole document with one chunk highlighted (the cited source in the UI).

The text view is the parsed text, the same text the model was given, so the chunk is always found in it (exactly, or ignoring
whitespace differences). Highlighting inside the original PDF or HTML is not attempted: the original file is shown next to it.
"""
import html
import re

from askdocs.parse import Block


def locate(text: str, chunk: str) -> tuple[int, int] | None:
    """Start and end of `chunk` in `text`: exact match first, then ignoring differences in whitespace."""
    i = text.find(chunk)
    if i >= 0:
        return i, i + len(chunk)
    words = chunk.split()
    if not words:
        return None
    m = re.search(r"\s+".join(re.escape(w) for w in words), text)
    return (m.start(), m.end()) if m else None


def highlighted_html(blocks: list[Block], chunk: str) -> tuple[str, bool]:
    """HTML for the whole parsed document with the chunk wrapped in <mark id="hit">, and whether it was found.
    Chunks never span blocks (a block is one heading section or one PDF page), so each block is searched on its own."""
    parts, found = [], False
    for b in blocks:
        label = b.meta.get("page")
        if label is not None:
            parts.append(f'<div class="label">Page {html.escape(str(label))}</div>')
        span = None if found else locate(b.text, chunk)
        if span:
            s, e = span
            parts.append(f'<div class="block">{html.escape(b.text[:s])}<mark id="hit">{html.escape(b.text[s:e])}</mark>'
                         f"{html.escape(b.text[e:])}</div>")
            found = True
        else:
            parts.append(f'<div class="block">{html.escape(b.text)}</div>')
    return "".join(parts), found


PAGE = """<style>
body{font-family:Source Sans Pro,-apple-system,Segoe UI,sans-serif;font-size:15px;line-height:1.55;color:#262730;margin:0;padding:4px 8px}
.block{white-space:pre-wrap;margin:0 0 14px}
.label{font-size:12px;color:#888;margin:10px 0 4px;text-transform:uppercase;letter-spacing:.05em}
mark{background:#ffe27a;padding:1px 0;border-radius:2px}
</style>%s<script>var h=document.getElementById('hit');if(h)h.scrollIntoView({block:'center'});</script>"""


def page(body: str) -> str:
    return PAGE % body
