"""Loads the three downloaded datasets into a mixed, many-tenant sample --
runnable standalone (`python scripts/load_datasets.py`) for ad-hoc
exploration of all three datasets at once.

The API no longer calls this on startup: it now boots the curated 2-tenant
demo from scripts/build_demo.py instead (one tenant of long documents, one
of short documents, each with 10 users), which is what the dashboard is
built around. `build_demo.py` does still import `_clean_newsgroup_text`
from here, since the header/quote/signature cleaning it does is needed by
any tenant built from raw 20-Newsgroups files.

Tenant mapping (also documented in data/README.md):
  - 20 Newsgroups -> one tenant per top-level category group (comp/rec/sci/talk)
  - Amazon Reviews 2023 -> one tenant per product category
  - arXiv -> one tenant per the four pulled domains (already tagged)
  - "lengths-demo" -> a synthetic tenant spanning tiny -> very-long text,
    since the spec's short-text rule and B_max budget need real length
    variety to exercise, and no single downloaded dataset alone spans the
    full range from a two-word post to a multi-thousand-token document.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from sti.pipeline import System

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"

NEWSGROUP_TENANT_MAP = {
    "comp": ["comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware",
             "comp.sys.mac.hardware", "comp.windows.x"],
    "rec": ["rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey"],
    "sci": ["sci.crypt", "sci.electronics", "sci.med", "sci.space"],
    "talk": ["talk.politics.guns", "talk.politics.mideast", "talk.politics.misc",
             "talk.religion.misc", "alt.atheism", "soc.religion.christian"],
    "misc": ["misc.forsale"],
}

AMAZON_CATEGORIES = ["All_Beauty", "Software", "Musical_Instruments", "Office_Products"]
ARXIV_TENANTS = ["cs", "physics", "q-bio", "econ_stat"]

TINY_TEXTS = ["Ok.", "Nice!", "No.", "Great!!", "Meh."]
SHORT_UGC_TEXTS = [
    "lol this is great!! 😂😂 best purchase ever",
    "waste of money. broke after 2 days 🙄",
    "shipping was fast, product works as described",
]


_HEADER_LINE_RE = re.compile(
    r"^(From|Subject|Organization|Lines|NNTP-Posting-Host|Distribution|"
    r"Reply-To|Sender|Keywords|Summary|Article-I\.D\.|References|"
    r"X-[A-Za-z-]+|In-Reply-To):",
    re.IGNORECASE,
)
_QUOTE_LINE_RE = re.compile(r"^\s*>")
_ATTRIBUTION_RE = re.compile(r"writes?\s*:?\s*$|wrote\s*:?\s*$", re.IGNORECASE)
_SIGNATURE_CUT_RE = re.compile(r"^--\s*$")


def _clean_newsgroup_text(raw: str) -> str:
    """Strips email-style headers, quoted-reply lines and signature blocks
    from a raw Usenet post. Without this, repeated boilerplate (quoted
    text, header fields) across many posts creates spurious near-duplicate
    sentence clusters that fragment topic discovery (observed: 20 docs ->
    175 "topics" from the fallback clusterer before this fix, almost all
    single quoted lines rather than real topics)."""
    lines = raw.split("\n")
    body_lines = []
    for line in lines:
        if _HEADER_LINE_RE.match(line):
            continue
        if _QUOTE_LINE_RE.match(line):
            continue
        if _ATTRIBUTION_RE.search(line) and len(line) < 80:
            continue
        if _SIGNATURE_CUT_RE.match(line):
            break
        body_lines.append(line)
    text = "\n".join(body_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_20newsgroups(limit_per_category: int = 6) -> list[tuple[str, str, dict]]:
    """Returns (tenant_id, text, metadata) tuples."""
    out = []
    base = DATA_ROOT / "20newsgroups" / "20news-18828"
    for tenant, categories in NEWSGROUP_TENANT_MAP.items():
        for category in categories:
            cat_dir = base / category
            if not cat_dir.exists():
                continue
            files = sorted(cat_dir.iterdir())[:limit_per_category]
            for f in files:
                try:
                    raw_text = f.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                text = _clean_newsgroup_text(raw_text)
                if not text:
                    continue
                out.append((f"news-{tenant}", text, {"source": "20newsgroups", "category": category}))
    return out


def load_amazon_reviews(limit_per_category: int = 15) -> list[tuple[str, str, dict]]:
    out = []
    base = DATA_ROOT / "amazon_reviews_2023"
    for category in AMAZON_CATEGORIES:
        path = base / f"reviews_{category}.jsonl"
        if not path.exists():
            continue
        with open(path) as f:
            for i, line in enumerate(f):
                if i >= limit_per_category:
                    break
                record = json.loads(line)
                text = (record.get("title", "") + ". " + record.get("text", "")).strip()
                if not text:
                    continue
                out.append(
                    (
                        f"amazon-{category.lower()}",
                        text,
                        {
                            "source": "amazon_reviews_2023",
                            "category": category,
                            "user_id": record.get("user_id"),
                            "rating": record.get("rating"),
                            "timestamp": record.get("timestamp"),
                        },
                    )
                )
    return out


def load_arxiv(limit_per_tenant: int = 20) -> list[tuple[str, str, dict]]:
    out = []
    base = DATA_ROOT / "arxiv"
    for tenant in ARXIV_TENANTS:
        path = base / f"arxiv_{tenant}.jsonl"
        if not path.exists():
            continue
        with open(path) as f:
            for i, line in enumerate(f):
                if i >= limit_per_tenant:
                    break
                record = json.loads(line)
                text = record["title"] + ". " + record["abstract"]
                out.append(
                    (
                        f"arxiv-{tenant}",
                        text,
                        {
                            "source": "arxiv",
                            "categories": record.get("categories", []),
                            "primary_category": record.get("primary_category"),
                        },
                    )
                )
    return out


def _make_long_text(num_paragraphs: int, sentences_per_para: int = 6) -> str:
    topics = [
        "The solar panel absorbs sunlight and converts it to electricity efficiently.",
        "Photovoltaic cells rely on the photoelectric effect discovered decades ago.",
        "Grid storage batteries smooth out supply during cloudy days reliably.",
        "Meanwhile the city council debated a new zoning law for downtown.",
        "Residents complained about parking shortages near the new stadium.",
        "The mayor proposed a shuttle service to ease congestion downtown.",
    ]
    paras = []
    for p in range(num_paragraphs):
        sents = [topics[(p + i) % len(topics)] for i in range(sentences_per_para)]
        paras.append(" ".join(sents))
    return "\n\n".join(paras)


def load_length_demo() -> list[tuple[str, str, dict]]:
    """Synthetic tenant spanning the full tiny -> very-long spectrum, since
    the real datasets alone don't cover every point on that range (per the
    task: 'if the datasets you downloaded don't have varying length of
    texts then do so too')."""
    out = []
    for t in TINY_TEXTS:
        out.append(("lengths-demo", t, {"source": "synthetic", "length_class": "tiny"}))
    for t in SHORT_UGC_TEXTS:
        out.append(("lengths-demo", t, {"source": "synthetic", "length_class": "short_ugc"}))
    out.append(("lengths-demo", _make_long_text(2), {"source": "synthetic", "length_class": "medium"}))
    out.append(("lengths-demo", _make_long_text(8), {"source": "synthetic", "length_class": "long"}))
    out.append(("lengths-demo", _make_long_text(30), {"source": "synthetic", "length_class": "very_long"}))
    return out


def build_demo_system(
    system: System,
    newsgroups_per_cat: int = 4,
    amazon_per_cat: int = 10,
    arxiv_per_tenant: int = 15,
    refit: bool = True,
    verbose: bool = True,
) -> dict:
    """Ingests all four sources into `system` and runs a topic refit per
    tenant. Returns timing/count stats."""
    stats = {"tenants": {}, "total_docs": 0, "seconds": 0.0}
    t0 = time.time()

    all_records = (
        load_20newsgroups(newsgroups_per_cat)
        + load_amazon_reviews(amazon_per_cat)
        + load_arxiv(arxiv_per_tenant)
        + load_length_demo()
    )

    for i, (tenant_id, text, metadata) in enumerate(all_records):
        doc_id = f"{tenant_id}-doc-{i}"
        system.ingest_document(tenant_id, text, doc_id=doc_id, metadata=metadata)
        stats["tenants"][tenant_id] = stats["tenants"].get(tenant_id, 0) + 1
        stats["total_docs"] += 1
        if verbose and stats["total_docs"] % 25 == 0:
            print(f"  ingested {stats['total_docs']}/{len(all_records)} documents...")

    if refit:
        for tenant_id in stats["tenants"]:
            refit_stats = system.refit_topics(tenant_id)
            if verbose:
                print(f"  refit {tenant_id}: {refit_stats}")

    stats["seconds"] = time.time() - t0
    return stats


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from sti.pipeline import System as _System  # noqa: E402  (after sys.path tweak)

    system = _System()
    stats = build_demo_system(system)
    print(json.dumps({"total_docs": stats["total_docs"], "seconds": round(stats["seconds"], 1),
                       "tenants": stats["tenants"]}, indent=2))
