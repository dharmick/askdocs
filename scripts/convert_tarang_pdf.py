"""Turn a chosen set of Tarang .md files into real PDFs with headless Chrome, then delete the .md.

    uv run python scripts/convert_tarang_pdf.py

The PDFs are what the PDF parser is tested on. Run once; rerunning skips files already converted.
The eval-case script finds converted files by name (policies/x.md -> policies/x.pdf).
"""
import subprocess, tempfile
from pathlib import Path
import markdown

CORP = Path(__file__).resolve().parents[1] / "corpus" / "tarang"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
TO_PDF = [
    "policies/returns-policy-v1-2025.md", "policies/returns-policy-v2-2026.md", "policies/shipping-policy.md",
    "policies/privacy-summary.md", "policies/care-guarantee.md",
    "suppliers/contract-bagru-block-prints.md", "suppliers/contract-chanderi-weavers.md", "suppliers/contract-varanasi-silk.md",
    "sops/courier-escalation-sop.md", "sops/order-fulfilment-sop.md",
    "hr/expense-policy.md", "hr/onboarding-handbook.md",
]
CSS = "body{font-family:Helvetica,Arial,sans-serif;font-size:12pt;line-height:1.4;margin:2cm}h1{font-size:20pt}h2{font-size:15pt}"

for rel in TO_PDF:
    src = CORP / rel
    if not src.exists(): continue
    html = f"<!DOCTYPE html><meta charset=utf-8><style>{CSS}</style>" + markdown.markdown(src.read_text(), extensions=["tables"])
    with tempfile.TemporaryDirectory() as td:
        h = Path(td) / "doc.html"; h.write_text(html)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={src.with_suffix('.pdf')}", h.as_uri()], check=True, capture_output=True)
    src.unlink()
    print("converted", rel)
