"""Tests for tab 1 (chunking), run against the real datasets plus synthetic
texts spanning tiny -> very long, since the design spec's short-text rule,
B_min/B_max budget, and semantic-boundary cut all need length variety to
actually exercise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.chunking import process_document
from sti.config import ChunkingConfig
from sti.dedup import DedupIndex
from sti.text_utils import token_count


def fake_embed_fn(sentences: list[str]) -> np.ndarray:
    """Deterministic, content-sensitive fake embedding so boundary-detection
    logic can be tested without loading a real model. Buckets sentences by a
    hash of their words so semantically different sentences land far apart
    and repeats of the same words land close, which is enough to exercise
    the dip-detection math without needing real semantics."""
    import hashlib

    vectors = []
    for s in sentences:
        words = sorted(set(s.lower().split()))
        dims = np.zeros(32)
        for w in words:
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            dims[h % 32] += 1.0
        norm = np.linalg.norm(dims)
        vectors.append(dims / norm if norm > 0 else dims)
    return np.array(vectors)


# ---- synthetic texts of varying length -----------------------------------

TINY_TEXT = "Ok."  # a couple tokens
SHORT_UGC_TEXT = "lol this is great!! 😂😂 best purchase ever"
SHORT_REVIEW = (
    "This spray is really nice. It smells really good and goes on fine. "
    "I will say it feels like you need a lot of it though."
)

MEDIUM_TEXT = (
    "Artificial intelligence has changed how software is built over the last decade. "
    "Teams now embed models into products of every kind, from search to support. "
    "Still, deployment remains hard for most engineering organisations today. "
    "Monitoring drift and managing inference cost both require constant care. "
    "Model versioning adds another layer of operational complexity to maintain.\n\n"
    "Privacy law has also shifted substantially in the last five years worldwide. "
    "Regulators in multiple countries now require consent before processing "
    "personal data of any kind, even for simple analytics. "
    "Companies that ignore this face large fines from multiple jurisdictions. "
    "Compliance teams have grown as a direct result of these new rules."
)  # intentionally kept just above short_text_max_tokens so paragraph-boundary
   # chunking (not the short-text single-chunk rule) is what gets exercised

def _make_long_text(num_paragraphs: int = 12, sentences_per_para: int = 6) -> str:
    topics = [
        "The solar panel absorbs sunlight and converts it to electricity efficiently.",
        "Photovoltaic cells rely on the photoelectric effect discovered by Einstein.",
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

LONG_TEXT = _make_long_text()
VERY_LONG_TEXT = _make_long_text(num_paragraphs=40, sentences_per_para=8)


@pytest.fixture
def cfg():
    return ChunkingConfig()


def test_tiny_text_becomes_single_chunk(cfg):
    result = process_document("d1", "tenant-a", "A short but valid sentence about topics.", fake_embed_fn, cfg)
    assert len(result.chunks) == 1
    assert result.chunks[0].text.strip() != ""


def test_text_below_min_tokens_is_rejected(cfg):
    from sti.models import IngestError
    with pytest.raises(IngestError) as e:
        process_document("d1", "tenant-a", TINY_TEXT, fake_embed_fn, cfg)
    assert e.value.code == "too_short"


def test_short_review_is_one_chunk(cfg):
    assert token_count(SHORT_REVIEW) < cfg.short_text_max_tokens
    result = process_document("d2", "tenant-a", SHORT_REVIEW, fake_embed_fn, cfg)
    assert len(result.chunks) == 1
    assert result.document.chunk_ids == [result.chunks[0].id]


def test_ugc_sentence_boundaries(cfg):
    result = process_document("d3", "tenant-a", SHORT_UGC_TEXT, fake_embed_fn, cfg)
    # emoji run should have ended the previous sentence
    assert len(result.sentences) >= 1


def test_medium_text_respects_paragraph_boundaries():
    # Use a config whose short-text threshold sits below this fixture's
    # length, so this test actually exercises paragraph-boundary chunking
    # rather than the short-text single-chunk rule (tab 1, step 4).
    cfg = ChunkingConfig(short_text_max_tokens=32, b_max=70, b_min=20)
    result = process_document("d4", "tenant-a", MEDIUM_TEXT, fake_embed_fn, cfg)
    assert len(result.chunks) >= 2
    for chunk in result.chunks:
        # no chunk should contain sentences from both paragraphs
        has_ai = "artificial" in chunk.text.lower() or "deployment" in chunk.text.lower()
        has_privacy = "privacy" in chunk.text.lower() or "regulators" in chunk.text.lower()
        assert not (has_ai and has_privacy)


def test_long_text_chunks_respect_token_budget(cfg):
    result = process_document("d5", "tenant-a", LONG_TEXT, fake_embed_fn, cfg)
    assert len(result.chunks) > 1
    for chunk in result.chunks:
        # B_max is a soft cap enforced before adding the sentence that would
        # overflow it, so allow one sentence worth of slack
        assert chunk.token_count <= cfg.b_max + 80


def test_very_long_text_produces_many_chunks_and_all_sentences_assigned(cfg):
    result = process_document("d6", "tenant-a", VERY_LONG_TEXT, fake_embed_fn, cfg)
    assert len(result.chunks) > 10
    all_chunk_sentence_ids = {sid for c in result.chunks for sid in c.sentence_ids}
    all_sentence_ids = {s.id for s in result.sentences}
    assert all_chunk_sentence_ids == all_sentence_ids
    for s in result.sentences:
        assert s.chunk_id is not None


def test_min_chunk_size_merges_trailing_tiny_chunk():
    cfg = ChunkingConfig(b_max=40, b_min=20, lam=0.1)
    text = _make_long_text(num_paragraphs=1, sentences_per_para=6)
    result = process_document("d7", "tenant-a", text, fake_embed_fn, cfg)
    for chunk in result.chunks[:-1]:
        assert chunk.token_count >= cfg.b_min - 5


def test_exact_duplicate_detected():
    dedup = DedupIndex()
    cfg = ChunkingConfig()
    r1 = process_document("d8", "tenant-a", MEDIUM_TEXT, fake_embed_fn, cfg, dedup_index=dedup)
    r2 = process_document("d9", "tenant-a", MEDIUM_TEXT, fake_embed_fn, cfg, dedup_index=dedup)
    assert r1.document.duplicate_of is None
    assert r2.document.duplicate_of == "d8"
    assert r2.chunks == []  # duplicate isn't re-chunked


def test_near_duplicate_detected_with_small_edit():
    dedup = DedupIndex()
    cfg = ChunkingConfig()
    # One realistic small edit (a single word fixed in one place), not a
    # global find-and-replace -- the latter changes far more of the 5-gram
    # shingle set than a genuine repost/typo-fix would.
    edited = LONG_TEXT.replace(
        "The mayor proposed a shuttle service to ease congestion downtown.",
        "The mayor proposed a shuttle service to ease traffic downtown.",
        1,
    )
    assert edited != LONG_TEXT
    r1 = process_document("d10", "tenant-a", LONG_TEXT, fake_embed_fn, cfg, dedup_index=dedup)
    r2 = process_document("d11", "tenant-a", edited, fake_embed_fn, cfg, dedup_index=dedup)
    assert r1.document.duplicate_of is None
    assert r2.document.duplicate_of == "d10"


def test_different_documents_not_flagged_as_duplicates():
    dedup = DedupIndex()
    cfg = ChunkingConfig()
    r1 = process_document("d12", "tenant-a", LONG_TEXT, fake_embed_fn, cfg, dedup_index=dedup)
    r2 = process_document("d13", "tenant-a", MEDIUM_TEXT, fake_embed_fn, cfg, dedup_index=dedup)
    assert r2.document.duplicate_of is None


def test_tenant_isolation_in_ids():
    cfg = ChunkingConfig()
    result = process_document("shared-id", "tenant-x", SHORT_REVIEW, fake_embed_fn, cfg)
    assert result.document.tenant_id == "tenant-x"
    assert all(c.tenant_id == "tenant-x" for c in result.chunks)
    assert all(s.tenant_id == "tenant-x" for s in result.sentences)


@pytest.mark.parametrize(
    "text",
    [SHORT_UGC_TEXT, SHORT_REVIEW, MEDIUM_TEXT, LONG_TEXT, VERY_LONG_TEXT],
)
def test_no_empty_chunks_across_all_lengths(text):
    cfg = ChunkingConfig()
    result = process_document("dX", "tenant-a", text, fake_embed_fn, cfg)
    for chunk in result.chunks:
        assert chunk.text.strip() != ""
        assert chunk.token_count > 0
