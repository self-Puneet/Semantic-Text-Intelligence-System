#!/usr/bin/env python3
"""Sample arXiv abstracts across several categories via the public Atom API.

No API key needed. Each category group is pulled separately so later
experiments can simulate a distinct tenant per scientific domain while
still exercising multi-label topic weights (arXiv papers often carry
several category tags, as called out in the spec's topic-modelling tab).
"""
import json
import time
import urllib.request
import xml.etree.ElementTree as ET

ATOM_NS = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

# One search query per simulated tenant/domain.
QUERIES = {
    "cs": "cat:cs.AI OR cat:cs.CL OR cat:cs.LG OR cat:cs.IR",
    "physics": "cat:physics.gen-ph OR cat:astro-ph.GA OR cat:cond-mat.mtrl-sci",
    "q-bio": "cat:q-bio.GN OR cat:q-bio.PE OR cat:q-bio.NC",
    "econ_stat": "cat:econ.GN OR cat:stat.ME OR cat:stat.ML",
}

PER_QUERY = 400
BATCH = 100
BASE_URL = "http://export.arxiv.org/api/query"


def fetch_batch(search_query, start):
    params = (
        f"search_query={urllib.parse.quote(search_query)}"
        f"&start={start}&max_results={BATCH}"
        f"&sortBy=submittedDate&sortOrder=descending"
    )
    url = f"{BASE_URL}?{params}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read()


def parse_entries(xml_bytes):
    root = ET.fromstring(xml_bytes)
    entries = []
    for entry in root.findall(f"{ATOM_NS}entry"):
        arxiv_id = entry.findtext(f"{ATOM_NS}id", default="").strip()
        title = " ".join(entry.findtext(f"{ATOM_NS}title", default="").split())
        summary = " ".join(entry.findtext(f"{ATOM_NS}summary", default="").split())
        published = entry.findtext(f"{ATOM_NS}published", default="")
        updated = entry.findtext(f"{ATOM_NS}updated", default="")
        authors = [
            a.findtext(f"{ATOM_NS}name", default="")
            for a in entry.findall(f"{ATOM_NS}author")
        ]
        categories = [
            c.get("term") for c in entry.findall(f"{ATOM_NS}category")
        ]
        primary_cat_el = entry.find(f"{ARXIV_NS}primary_category")
        primary_category = primary_cat_el.get("term") if primary_cat_el is not None else None
        entries.append(
            {
                "id": arxiv_id,
                "title": title,
                "abstract": summary,
                "authors": authors,
                "categories": categories,
                "primary_category": primary_category,
                "published": published,
                "updated": updated,
            }
        )
    return entries


def main():
    import urllib.parse as _up
    globals()["urllib"].parse = _up  # ensure urllib.parse is accessible

    for tenant, query in QUERIES.items():
        out_path = f"arxiv_{tenant}.jsonl"
        seen_ids = set()
        with open(out_path, "w") as f:
            start = 0
            while start < PER_QUERY:
                try:
                    xml_bytes = fetch_batch(query, start)
                except Exception as e:
                    print(f"  [warn] {tenant} start={start} failed: {e}")
                    break
                entries = parse_entries(xml_bytes)
                if not entries:
                    break
                for e in entries:
                    if e["id"] in seen_ids:
                        continue
                    seen_ids.add(e["id"])
                    e["tenant"] = tenant
                    f.write(json.dumps(e) + "\n")
                start += BATCH
                time.sleep(3)  # be polite to arXiv's API rate limits
        print(f"{tenant}: wrote {len(seen_ids)} records -> {out_path}")


if __name__ == "__main__":
    main()
