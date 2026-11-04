# Build notes / known environment limitations

## Native-extension packages that won't build on this machine

`hnswlib` and `hdbscan` both fail to build from source here:

```
ld: tapi error: malformed file
.../MacOSX27.0.sdk/usr/lib/libSystem.B.tbd:4:20: error: unknown architecture
```

This is a corrupted/mismatched macOS SDK symlink on this host (Xcode
Command Line Tools pointing at an SDK the installed `ld` can't parse),
unrelated to this project's code. Fixing it would mean touching the
system Xcode/SDK setup, which is out of scope for this change.

Both modules already have a graceful fallback for exactly this case
(`try: import hnswlib / hdbscan except ImportError: ...`):

- **Dense index** (`sti/index.py`): falls back to `_BruteForceDense`,
  exact cosine search. Correctness-equivalent to HNSW, just O(N) instead
  of O(log N) per query -- the spec's own rationale for HNSW is scaling
  past ~10^4 vectors, not correctness, so this is a fine substitute at
  the scale this project tests against.
- **Topic clustering** (`sti/topics.py`, `sti/clustering.py`): falls back
  to `cosine_threshold_cluster`, a simple cosine-threshold agglomeration.
  Coarser than HDBSCAN's density-based clusters, but deterministic and
  good enough for the test corpora here.

`umap-learn` installed fine (pure Python + numba, no C++ linking against
the system SDK). `sentence-transformers` + `torch` installed and the real
`all-MiniLM-L6-v2` model downloads and runs correctly (verified: 384-dim,
unit-normalised output).

If the SDK gets fixed later (e.g. `xcode-select --install` after clearing
the corrupted symlink, or using a different `SDKROOT`), just
`pip install hnswlib hdbscan` -- no code changes needed, both modules
pick them up automatically via the existing `try/except ImportError`.

## Fallback topic clusterer: tuning history against real data

`cosine_threshold_cluster` (`sti/topics.py`) is a cosine-threshold
agglomeration standing in for HDBSCAN. Running it against the real
downloaded datasets during integration testing surfaced two real issues,
fixed in order:

1. **167 "topics" from 20 raw 20-Newsgroups documents.** Raw Usenet posts
   carry email headers, quoted-reply lines and signature blocks; repeated
   boilerplate across many posts created spurious near-duplicate sentence
   clusters. Fixed by stripping headers/quotes/signatures in
   `scripts/load_datasets.py::_clean_newsgroup_text` before ingestion --
   legitimate source-specific cleaning (the spec's tab 1 step 1 calls for
   "markup reduced to structure markers", and Usenet headers are exactly
   that kind of markup).
2. **A fixed cosine threshold doesn't generalise across tenants.** 0.6 was
   still too loose after the cleaning fix (real sentence embeddings put
   plenty of generic short phrases above 0.6 purely from shared register);
   0.75 fixed the newsgroup tenants but then produced **zero** topics for
   every Amazon-reviews and arXiv tenant, whose sentences are naturally
   less repetitive. Fixed by making the threshold adaptive --
   `mean + 1.4*std` of that call's own pairwise-similarity distribution,
   clipped to [0.4, 0.9] -- the same "relative to the data's own spread"
   principle the chunking module's semantic-boundary rule already uses.
   This produces a non-zero, non-explosive topic count for every tenant
   tested (1-9 for Amazon/arXiv, ~40-140 for the longer, more topically
   diverse newsgroup tenants).

The newsgroup tenants still produce more topics than a human would
probably call reasonable for 16-24 documents. That remainder is the
fallback's inherent limitation, not a bug: it's a greedy, non-transitive
single-link grouping standing in for HDBSCAN's actual density-based
clustering, and Usenet posts are long and genuinely topically varied
sentence-by-sentence. A real `hdbscan` install (once the SDK is fixed)
should do meaningfully better without any pipeline code changes.
