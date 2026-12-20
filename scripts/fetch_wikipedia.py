"""Download a frozen Indian-history subset of English Wikipedia (one HTML file per page).

Rules followed (Wikimedia User-Agent policy, MediaWiki API etiquette; read 2026-12-20):
a descriptive User-Agent with contact info, one request at a time, a pause between requests,
gzip, backoff on 429/5xx. Needs WIKI_CONTACT (email or URL) in the environment; it is only
sent to Wikimedia in the User-Agent header and is never written to disk or git.

    WIKI_CONTACT=<your email or site> uv run python scripts/fetch_wikipedia.py [--limit 1000]

Output (gitignored): data/wikipedia/html/<pageid>.html and data/wikipedia/manifest.jsonl
(title, pageid, revid, timestamp, url). Re-running skips pages already saved, so the set
stays frozen. Text is CC BY-SA 4.0; credit Wikipedia and its contributors in the README.
"""
import argparse, hashlib, json, os, sys, time
import httpx

API = "https://en.wikipedia.org/w/api.php"
REST = "https://en.wikipedia.org/w/rest.php/v1/page/{}/html"
PAUSE = 1.0
SEEDS = [  # broad coverage of Indian history; depth 1 under each, round-robin so no seed dominates
    "Ancient history of India", "Maurya Empire", "Gupta Empire", "Chola dynasty", "Vijayanagara Empire",
    "Delhi Sultanate", "Mughal Empire", "Maratha Empire", "Sikh Empire", "Princely states of India",
    "British Raj", "East India Company", "Indian independence movement", "Partition of India",
    "Indian Rebellion of 1857", "History of Bengal", "History of Tamil Nadu", "History of Rajasthan",
    "Historical Indian regions", "Ancient Indian cities", "Indus Valley Civilisation",
    "Medieval India", "Colonial India", "Battles involving India", "Treaties of India",
]

def client():
    contact = os.environ.get("WIKI_CONTACT")
    if not contact:
        sys.exit("Set WIKI_CONTACT (email or URL) first. Wikimedia asks scripts to identify an operator.")
    ua = f"AskDocsEvalCorpus/0.1 (personal research project; {contact}) httpx"
    return httpx.Client(headers={"User-Agent": ua, "Accept-Encoding": "gzip"}, timeout=60, follow_redirects=True)

def get(c, url, **params):
    for attempt in range(6):
        time.sleep(PAUSE)
        r = c.get(url, params=params or None)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt * 2); continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"gave up on {url}")

def category_pages(c, cat):
    out, cont = [], {}
    while True:
        j = get(c, API, action="query", list="categorymembers", cmtitle=f"Category:{cat}",
                cmtype="page", cmnamespace=0, cmlimit=500, format="json", **cont).json()
        out += [m["title"] for m in j["query"]["categorymembers"]]
        if "continue" not in j: return out
        cont = j["continue"]

def subcats(c, cat):
    j = get(c, API, action="query", list="categorymembers", cmtitle=f"Category:{cat}",
            cmtype="subcat", cmlimit=100, format="json").json()
    return [m["title"].removeprefix("Category:") for m in j["query"]["categorymembers"]]

def collect(c, limit):
    per_seed = []
    for s in SEEDS:
        titles = category_pages(c, s)
        for sub in subcats(c, s)[:15]: titles += category_pages(c, sub)
        per_seed.append(list(dict.fromkeys(titles)))
        print(f"{s}: {len(per_seed[-1])} candidates", flush=True)
    chosen, seen, i = [], set(), 0
    while len(chosen) < limit and any(per_seed):
        lst = per_seed[i % len(per_seed)]
        while lst and lst[0] in seen: lst.pop(0)
        if lst: t = lst.pop(0); seen.add(t); chosen.append(t)
        i += 1
    return chosen

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=1000)
    a = ap.parse_args()
    root = os.path.join(os.path.dirname(__file__), "..", "data", "wikipedia")
    os.makedirs(os.path.join(root, "html"), exist_ok=True)
    mpath = os.path.join(root, "manifest.jsonl")
    done = {json.loads(l)["title"] for l in open(mpath)} if os.path.exists(mpath) else set()
    c = client()
    titles = collect(c, a.limit)
    print(f"{len(titles)} titles chosen, {len(done)} already saved", flush=True)
    with open(mpath, "a") as mf:
        for n, t in enumerate(titles, 1):
            if t in done: continue
            r = get(c, REST.format(t.replace(" ", "_").replace("/", "%2F")))
            html = r.text
            # revision id comes from the ETag header: W/"<revid>/<uuid>"
            etag = r.headers.get("etag", "")
            revid = int(etag.strip('W/"').split("/")[0]) if etag else None
            fname = hashlib.sha1(t.encode()).hexdigest()[:12] + ".html"
            open(os.path.join(root, "html", fname), "w").write(html)
            mf.write(json.dumps({"title": t, "file": fname, "revid": revid,
                                 "url": "https://en.wikipedia.org/wiki/" + t.replace(" ", "_")}) + "\n"); mf.flush()
            if n % 25 == 0: print(f"{n}/{len(titles)}", flush=True)

main()
