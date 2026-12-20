"""Clean the downloaded Wikipedia pages and write the final document set.

    uv run python scripts/prep_wikipedia.py

Reads data/wikipedia/html + manifest.jsonl, writes data/wikipedia/docs/<Title>.html or .pdf
(every second page, by sorted title, becomes a real PDF through headless Chrome). Removes what is
not content: scripts, styles, images, citation markers, navigation boxes, sidebars, maintenance
banners, and the sections Notes, References, External links, Further reading, See also, Bibliography.
The cleaning is done here, not in the generic HTML parser, because a company document may have a
section called "References" that matters. Text is CC BY-SA 4.0 (Wikipedia and its contributors).
"""
import json, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1] / "data" / "wikipedia"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DROP_SECTIONS = {"notes", "references", "external links", "further reading", "see also", "bibliography",
                 "citations", "footnotes", "sources"}
DROP_SELECT = ["script", "style", "link", "meta", "img", "figure", "audio", "video", "sup.mw-ref",
               ".mw-references-wrap", ".reflist", ".navbox", ".sidebar", ".ambox", ".hatnote", ".metadata",
               ".mbox-small", ".mw-editsection", ".noprint", "style", "[role=navigation]"]
CSS = "body{font-family:Georgia,serif;font-size:11pt;line-height:1.4;margin:1.8cm}h1{font-size:22pt}h2{font-size:16pt}table{border-collapse:collapse;font-size:9pt}td,th{border:1px solid #aaa;padding:2px 5px}"


def clean(raw: str, title: str) -> str:
    s = BeautifulSoup(raw, "lxml")
    for sel in DROP_SELECT:
        for t in s.select(sel): t.decompose()
    for sec in s.find_all("section"):
        h = sec.find(["h2"], recursive=False) or sec.find("h2")
        if h and h.get_text(" ", strip=True).lower() in DROP_SECTIONS:
            sec.decompose()
    body = s.find("body") or s
    for t in body.find_all(True):
        t.attrs = {k: v for k, v in t.attrs.items() if k in ("colspan", "rowspan")}
    inner = "".join(str(c) for c in body.children)
    return f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body><h1>{title}</h1>{inner}</body></html>'


def to_pdf(html_path: Path, pdf_path: Path):
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                        f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, capture_output=True, timeout=180)


def main():
    docs = ROOT / "docs"; docs.mkdir(exist_ok=True)
    man = sorted((json.loads(l) for l in open(ROOT / "manifest.jsonl")), key=lambda m: m["title"])
    pdf_jobs = []
    for i, m in enumerate(man):
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", m["title"].replace(" ", "_"))[:120]
        html = clean((ROOT / "html" / m["file"]).read_text(), m["title"])
        if i % 2 == 0:
            (docs / f"{slug}.html").write_text(html)
        else:
            tmp = ROOT / "tmp"; tmp.mkdir(exist_ok=True)
            (tmp / f"{slug}.html").write_text(html)
            pdf_jobs.append((tmp / f"{slug}.html", docs / f"{slug}.pdf"))
    todo = [j for j in pdf_jobs if not j[1].exists()]
    print(f"{len(man) - len(pdf_jobs)} html written, {len(todo)} pdf to make", flush=True)
    def run(j):
        try: to_pdf(*j)
        except Exception as e: print("FAILED", j[0].name, e, flush=True)
    with ThreadPoolExecutor(4) as ex:
        for n, _ in enumerate(ex.map(run, todo), 1):
            if n % 50 == 0: print(f"{n}/{len(todo)} pdf", flush=True)

main()
