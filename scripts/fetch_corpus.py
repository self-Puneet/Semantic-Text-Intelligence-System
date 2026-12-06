"""Fetch the demo corpus from public sources (no API keys needed).

  arXiv      -> data/corpus/arxiv_pool.jsonl   real abstracts + their arXiv
                categories (ground truth for topic/multi-topic evaluation).
                Sampled from six monthly windows per area so papers have a
                real spread of publication dates (the freshness signal).
  Wikipedia  -> data/corpus/wiki.jsonl         long-form sectioned articles
                (headings preserved as markdown "##" lines).

Usage:  python scripts/fetch_corpus.py [--arxiv] [--wiki] [--per-window 100]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from taxonomy import AREAS, areas_for_categories  # noqa: E402

OUT = ROOT / "data" / "corpus"
UA = "corpus-builder/1.0 (research prototype; contact via repository issues)"
NS = {"a": "http://www.w3.org/2005/Atom", "ax": "http://arxiv.org/schemas/atom"}

WINDOWS = [
    ("202601010000", "202601312359"), ("202603010000", "202603312359"),
    ("202605010000", "202605312359"), ("202607010000", "202607312359"),
    ("202609010000", "202609302359"), ("202611010000", "202611302359"),
]


def http_get(url: str, retries: int = 6) -> bytes:
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            wait = int(e.headers.get("Retry-After", 0) or 0) if e.code == 429 else 0
            time.sleep(max(wait, 20 * (i + 1)) if e.code == 429 else 5 * (i + 1))
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"GET failed: {url}: {last}")


def clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def fetch_arxiv(per_window: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    path = OUT / "arxiv_pool.jsonl"
    n_total = 0
    with open(path, "w") as f:
        for area, spec in AREAS.items():
            n_area = 0
            for lo, hi in WINDOWS:
                q = f"({spec['arxiv_query']}) AND submittedDate:[{lo} TO {hi}]"
                url = ("https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
                    "search_query": q, "start": 0, "max_results": per_window,
                    "sortBy": "submittedDate", "sortOrder": "descending"}))
                root = ET.fromstring(http_get(url))
                for e in root.findall("a:entry", NS):
                    aid = e.findtext("a:id", "", NS).rsplit("/abs/", 1)[-1]
                    base = re.sub(r"v\d+$", "", aid)
                    if base in seen:
                        continue
                    title = clean_ws(e.findtext("a:title", "", NS))
                    abstract = clean_ws(e.findtext("a:summary", "", NS))
                    if len(abstract) < 400 or not title:
                        continue
                    cats = [c.get("term") for c in e.findall("a:category", NS)]
                    prim = e.find("ax:primary_category", NS)
                    primary = prim.get("term") if prim is not None else (cats[0] if cats else "")
                    seen.add(base)
                    rec = {
                        "id": base, "title": title, "abstract": abstract,
                        "published": e.findtext("a:published", "", NS),
                        "authors": [clean_ws(a.findtext("a:name", "", NS)) for a in e.findall("a:author", NS)][:4],
                        "categories": cats, "primary_category": primary,
                        "query_area": area, "areas": areas_for_categories(cats),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_area += 1
                    n_total += 1
                f.flush()
                time.sleep(3.3)  # arXiv API etiquette: <= 1 request / 3 s
            print(f"[arxiv] {area}: {n_area} papers (total {n_total})", flush=True)


_DROP_SECTIONS = {"references", "external links", "see also", "further reading", "notes", "bibliography",
                  "sources", "footnotes", "citations", "general and cited references", "works cited"}


def _to_markdown_sections(text: str, max_chars: int) -> str:
    """Wikipedia plain extracts mark sections as '== Heading =='. Convert to
    '## Heading' lines, drop non-prose tail sections, cap length at a
    section/paragraph boundary."""
    out: list[str] = []
    skipping = False
    size = 0
    for line in text.split("\n"):
        m = re.match(r"^(={2,5})\s*(.+?)\s*\1\s*$", line)
        if m:
            level = len(m.group(1))
            title = m.group(2)
            skipping = title.strip().lower() in _DROP_SECTIONS
            if skipping:
                continue
            line = "#" * level + " " + title
        elif skipping:
            continue
        if size + len(line) > max_chars and size > max_chars * 0.6 and (not line.strip() or line.startswith("#")):
            break
        out.append(line)
        size += len(line) + 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def fetch_wiki(max_chars: int = 9000) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "wiki.jsonl"
    done_titles: set[str] = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                done_titles.add(json.loads(line)["req_title"])
    n = len(done_titles)
    with open(path, "a") as f:
        for area, spec in AREAS.items():
            for title in spec["wiki"]:
                if title in done_titles:
                    continue
                url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
                    "action": "query", "prop": "extracts|info", "explaintext": 1, "redirects": 1,
                    "inprop": "url", "format": "json", "titles": title})
                try:
                    data = json.loads(http_get(url))
                    page = next(iter(data["query"]["pages"].values()))
                    text = page.get("extract", "")
                except Exception as e:  # noqa: BLE001
                    print(f"[wiki] FAIL {title}: {e}", flush=True)
                    continue
                if len(text) < 1500:
                    print(f"[wiki] skip (too short) {title}", flush=True)
                    continue
                body = _to_markdown_sections(text, max_chars)
                rec = {"req_title": title, "title": page["title"], "area": area, "text": body, "url": page.get("fullurl", ""),
                       "pageid": page.get("pageid")}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n += 1
                time.sleep(1.5)
            print(f"[wiki] {area}: done (total {n})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arxiv", action="store_true")
    ap.add_argument("--wiki", action="store_true")
    ap.add_argument("--per-window", type=int, default=100)
    args = ap.parse_args()
    if not (args.arxiv or args.wiki):
        args.arxiv = args.wiki = True
    if args.wiki:
        fetch_wiki()
    if args.arxiv:
        fetch_arxiv(args.per_window)
    print("DONE", flush=True)
