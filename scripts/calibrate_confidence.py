"""Calibrate the low-confidence ("nothing in the corpus about this") thresholds.

In-domain probes: the hand-written topical + cross-field queries and held-out paper titles.
Off-domain probes: cooking, sports, symbols, numbers, stop-words, non-English, gibberish.
Prints the distributions of (top cosine, top cross-encoder probability) and the best separating thresholds.

    python scripts/calibrate_confidence.py
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import CROSS_QUERIES, QUERIES  # noqa: E402
from sti.config import SystemConfig  # noqa: E402
from sti.pipeline import System  # noqa: E402
from sti.store import PgStore  # noqa: E402

TENANT = "nexio-hub"
DSN = os.environ.get("STI_DATABASE_URL", "postgresql://sti:sti_dev_pw@localhost/sti")
OFF = ["how to bake sourdough bread", "best pizza recipe near me", "who won the football world cup", "celebrity gossip news today",
       "cheap flights to paris", "how to train a puppy", "!!!???", "12345 67890", "the and of to in", "asdf qwer zxcv jkl",
       "iphone vs android camera comparison", "weather tomorrow in london", "yoga poses for back pain", "wedding dress ideas",
       "nba playoffs schedule", "como hacer una paella", "ich suche ein gutes restaurant", "le meilleur fromage de france",
       "horoscope for aries this week", "used car prices in texas", "knitting patterns for beginners", "minecraft redstone tutorial"]


def main() -> None:
    system = System(SystemConfig(), store=PgStore(DSN))
    system.load_from_store()
    ins = [q for qs in QUERIES.values() for q in qs] + [q for q, _ in CROSS_QUERIES]
    used = set(json.loads((ROOT / "data/demo/pool_used_ids.json").read_text()))
    pool = [json.loads(l) for l in (ROOT / "data/corpus/arxiv_pool.jsonl").read_text().splitlines() if l.strip()]
    pool = [r for r in pool if r["id"] not in used]
    random.Random(5).shuffle(pool)
    ins += [r["title"] for r in pool[:60]]

    def sig(q):
        r = system.search_full(TENANT, q, top_k=10, rerank=True, return_candidates=True)
        c = r["_candidates"]
        return max(x["semantic"] for x in c), max(x.get("rerank", 0) for x in c)

    A = np.array([sig(q) for q in ins]); B = np.array([sig(q) for q in OFF])
    for name, M in (("in-domain", A), ("off-domain", B)):
        print(name, "n=%d" % len(M))
        for j, lab in enumerate(("top cosine", "top rerank")):
            print("  %-10s min %.3f p5 %.3f p25 %.3f median %.3f max %.3f" % (lab, M[:, j].min(), np.percentile(M[:, j], 5), np.percentile(M[:, j], 25), np.median(M[:, j]), M[:, j].max()))
    best = None
    for tc in np.arange(0.2, 0.7, 0.01):
        for tr in [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]:
            for sc in [0.5, 0.55, 0.6, 0.65, 0.7, 1.1]:
                ok_in = ((A[:, 0] >= tc) & ((A[:, 1] >= tr) | (A[:, 0] >= sc))).mean()
                rej_off = 1 - ((B[:, 0] >= tc) & ((B[:, 1] >= tr) | (B[:, 0] >= sc))).mean()
                score = 0.5 * ok_in + 0.5 * rej_off - (0.5 if ok_in < 0.97 else 0)
                if best is None or score > best[0]:
                    best = (score, tc, tr, sc, ok_in, rej_off)
    print("best: min_top_cosine=%.2f min_top_rerank=%.2f strong_cosine=%.2f  in-domain kept %.3f  off-domain flagged %.3f" % best[1:])
    out = {"min_top_cosine": round(float(best[1]), 2), "min_top_rerank": best[2], "strong_cosine": best[3],
           "in_domain_kept": round(float(best[4]), 3), "off_domain_flagged": round(float(best[5]), 3), "n_in": len(A), "n_off": len(B)}
    Path(ROOT / "data/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/results/confidence.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
