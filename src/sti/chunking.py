"""Tab 1: text normalisation, dedup, sentence segmentation, chunk packing.

Chunking needs sentence *embeddings* for the semantic-boundary rule, but the
spec is explicit that this costs nothing extra because topic modelling
(tab 3) reuses the same sentence embeddings. To keep this module decoupled
from the embeddings module, the embedder is injected as a callable
(`embed_fn: list[str] -> np.ndarray`) rather than imported directly.
"""
from __future__ import annotations

import uuid

import numpy as np

from .config import ChunkingConfig
from .dedup import DedupIndex, content_hash
from .models import Chunk, ChunkingResult, Document, Sentence
from .segmentation import segment_sentences
from .text_utils import normalize_text, split_paragraphs, token_count

EmbedFn = "callable[[list[str]], np.ndarray]"


def _looks_like_ugc(text: str) -> bool:
    """Heuristic: short average line length / lots of line breaks relative
    to sentence-ending punctuation suggests informal, user-generated text
    rather than edited prose."""
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) <= 1:
        return len(text) < 280 and text.count(".") <= 1
    avg_len = sum(len(l) for l in lines) / len(lines)
    return avg_len < 120


def _semantic_cut_points(embeddings: np.ndarray, lam: float) -> set[int]:
    """Indices i such that a cut is allowed *after* sentence i, because the
    similarity to i+1 dips well below the paragraph's own mean (tab 1 math)."""
    n = embeddings.shape[0]
    if n < 3:
        return set()
    sims = np.array([float(np.dot(embeddings[i], embeddings[i + 1])) for i in range(n - 1)])
    mu = float(sims.mean())
    sd = float(sims.std())
    cuts = set()
    for i, s in enumerate(sims):
        if s < mu - lam * sd:
            cuts.add(i)  # cut after sentence index i
    return cuts


def _pack_paragraph(
    sentences: list[str],
    embeddings: np.ndarray,
    cfg: ChunkingConfig,
) -> list[list[int]]:
    """Returns groups of sentence indices (within this paragraph) forming chunks."""
    n = len(sentences)
    if n == 0:
        return []
    cut_after = _semantic_cut_points(embeddings, cfg.lam) if n >= 3 else set()
    token_counts = [token_count(s) for s in sentences]

    groups: list[list[int]] = []
    current: list[int] = []
    current_tokens = 0
    for i in range(n):
        projected = current_tokens + token_counts[i]
        would_overflow = current and projected > cfg.b_max
        semantic_cut = (i - 1) in cut_after and current_tokens >= cfg.b_min
        if (would_overflow or semantic_cut) and current:
            groups.append(current)
            current = []
            current_tokens = 0
        current.append(i)
        current_tokens += token_counts[i]

    if current:
        # minimum-size rule: merge a trailing tiny chunk into the previous one
        if groups and current_tokens < cfg.b_min:
            groups[-1].extend(current)
        else:
            groups.append(current)
    return groups


def chunk_paragraph_with_overlap(groups: list[list[int]], overlap: int) -> list[list[int]]:
    """Add a one-sentence overlap between consecutive chunks of the same
    paragraph so a fact split across a boundary is retrievable from either side."""
    if overlap <= 0 or len(groups) <= 1:
        return groups
    out = [list(groups[0])]
    for g in groups[1:]:
        prev = out[-1]
        carry = prev[-overlap:] if len(prev) > overlap else prev[:]
        out.append(carry + g)
    return out


def process_document(
    doc_id: str,
    tenant_id: str,
    raw_text: str,
    embed_fn,
    cfg: ChunkingConfig | None = None,
    dedup_index: DedupIndex | None = None,
    metadata: dict | None = None,
) -> ChunkingResult | None:
    """Full tab-1 pipeline for one document. Returns None if the document is
    an exact or near duplicate of one already seen by `dedup_index`."""
    cfg = cfg or ChunkingConfig()
    normalized = normalize_text(raw_text)
    doc_hash = content_hash(normalized)

    if dedup_index is not None:
        dup_of, _j = dedup_index.check(doc_id, normalized)
        if dup_of is not None:
            doc = Document(
                id=doc_id,
                tenant_id=tenant_id,
                text=normalized,
                raw_text=raw_text,
                content_hash=doc_hash,
                duplicate_of=dup_of,
                metadata=metadata or {},
            )
            return ChunkingResult(document=doc, sentences=[], chunks=[])

    is_ugc = _looks_like_ugc(normalized)
    paragraphs = split_paragraphs(normalized) or [normalized]

    doc = Document(
        id=doc_id,
        tenant_id=tenant_id,
        text=normalized,
        raw_text=raw_text,
        content_hash=doc_hash,
        metadata=metadata or {},
    )

    all_sentences: list[Sentence] = []
    all_chunks: list[Chunk] = []
    sent_order = 0
    chunk_order = 0

    # Short-text rule (step 4): below short_text_max_tokens the whole
    # document becomes exactly one chunk, skipping semantic-boundary cuts.
    whole_doc_tokens = token_count(normalized)
    force_single_chunk = whole_doc_tokens <= cfg.short_text_max_tokens

    # Each paragraph's sentence texts/ids/embeddings, kept side by side so the
    # short-text rule can later flatten everything into a single chunk
    # without losing any paragraph past the first.
    para_records: list[tuple[list[str], list[str], np.ndarray]] = []

    for para in paragraphs:
        para_sentences = segment_sentences(para, is_ugc=is_ugc)
        if not para_sentences:
            continue
        embeddings = embed_fn(para_sentences) if para_sentences else np.zeros((0, 1))

        sent_ids_this_para = []
        for text in para_sentences:
            sid = f"{doc_id}-s{sent_order}"
            sent_ids_this_para.append(sid)
            sent_order += 1

        for idx, (sid, text) in enumerate(zip(sent_ids_this_para, para_sentences)):
            all_sentences.append(
                Sentence(
                    id=sid,
                    tenant_id=tenant_id,
                    document_id=doc_id,
                    chunk_id=None,
                    text=text,
                    order=len(all_sentences),
                    token_count=token_count(text),
                    embedding=embeddings[idx] if idx < len(embeddings) else None,
                )
            )
        para_records.append((para_sentences, sent_ids_this_para, embeddings))

    if force_single_chunk:
        # The whole document (every paragraph) collapses into one chunk.
        flat_texts = [t for texts, _, _ in para_records for t in texts]
        flat_sent_ids = [sid for _, sids, _ in para_records for sid in sids]
        if flat_sent_ids:
            cid = f"{doc_id}-c0"
            chunk_text = " ".join(flat_texts)
            all_chunks.append(
                Chunk(
                    id=cid,
                    tenant_id=tenant_id,
                    document_id=doc_id,
                    text=chunk_text,
                    order=0,
                    sentence_ids=flat_sent_ids,
                    token_count=token_count(chunk_text),
                )
            )
            sent_by_id = {s.id: s for s in all_sentences}
            for sid in flat_sent_ids:
                sent_by_id[sid].chunk_id = cid
    else:
        for para_sentences, sent_ids_this_para, embeddings in para_records:
            groups = _pack_paragraph(para_sentences, embeddings, cfg)
            groups = chunk_paragraph_with_overlap(groups, cfg.overlap_sentences)

            sent_by_id = {s.id: s for s in all_sentences}
            for group in groups:
                chunk_text = " ".join(para_sentences[i] for i in group)
                cid = f"{doc_id}-c{chunk_order}"
                chunk_sent_ids = [sent_ids_this_para[i] for i in group]
                all_chunks.append(
                    Chunk(
                        id=cid,
                        tenant_id=tenant_id,
                        document_id=doc_id,
                        text=chunk_text,
                        order=chunk_order,
                        sentence_ids=chunk_sent_ids,
                        token_count=token_count(chunk_text),
                    )
                )
                for sid in chunk_sent_ids:
                    sent_by_id[sid].chunk_id = cid
                chunk_order += 1

    doc.chunk_ids = [c.id for c in all_chunks]
    return ChunkingResult(document=doc, sentences=all_sentences, chunks=all_chunks)
