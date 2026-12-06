"""Tab 1: validation, markup reduction, dedup, structure parsing, sentence
segmentation, structure-aware + semantic-boundary chunk packing.

Chunking needs sentence *embeddings* for the semantic-boundary rule, but the spec
is explicit that this costs nothing extra because topic modelling (tab 3) reuses
the same sentence embeddings. The embedder is therefore injected as a callable
(`embed_fn: list[str] -> np.ndarray`) and ALL of a document's sentences are
embedded in one batch (the first version embedded paragraph by paragraph, so a
50-paragraph article made 50 tiny, inefficient encoder calls).

Chunk packing rules (in priority order):
  1. never cross a heading (a heading change starts a new chunk);
  2. never exceed B_max tokens;
  3. cut at a semantic dip (adjacent-sentence cosine < section mean - lambda*std)
     once the chunk holds >= B_min tokens;
  4. cut at a paragraph boundary once the chunk holds >= target_fraction * B_max;
  5. consecutive chunks of one section overlap by `overlap_sentences`;
  6. a tiny leftover (< B_min/2 tokens) is merged into its neighbour.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .config import ChunkingConfig
from .dedup import DedupIndex, content_hash
from .models import Chunk, ChunkingResult, Document, IngestError, Sentence
from .segmentation import segment_sentences
from .text_utils import (
    Block,
    clean_markup,
    detect_language,
    has_structure,
    normalize_text,
    token_count,
)
import re

EmbedFn = "callable[[list[str]], np.ndarray]"


def _looks_like_ugc(text: str) -> bool:
    """Heuristic: short average line length / lots of line breaks relative to
    sentence-ending punctuation suggests informal text where each line break is
    itself a boundary (tab 1, step 3)."""
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) <= 1:
        return len(text) < 280 and text.count(".") <= 1
    avg_len = sum(len(l) for l in lines) / len(lines)
    return avg_len < 120


def _semantic_cut_points(embeddings: np.ndarray, lam: float) -> set[int]:
    """Indices i such that a cut is allowed *after* sentence i, because similarity to
    i+1 dips well below the section's own mean (tab 1 math: mu - lambda*sigma)."""
    n = embeddings.shape[0]
    if n < 3:
        return set()
    sims = np.einsum("ij,ij->i", embeddings[:-1], embeddings[1:])
    mu, sd = float(sims.mean()), float(sims.std())
    return {i for i, s in enumerate(sims) if s < mu - lam * sd}


def _pack_run(
    tok: list[int], para: list[int], cut_after: set[int], cfg: ChunkingConfig
) -> list[list[int]]:
    """Greedy packing of one section's sentences (indices 0..n-1) into chunks."""
    n = len(tok)
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_tokens = 0
    for i in range(n):
        if cur:
            overflow = cur_tokens + tok[i] > cfg.b_max
            sem_cut = (i - 1) in cut_after and cur_tokens >= cfg.b_min
            para_cut = para[i] != para[i - 1] and cur_tokens >= cfg.b_max * cfg.target_fraction
            if overflow or sem_cut or para_cut:
                groups.append(cur)
                cur, cur_tokens = [], 0
        cur.append(i)
        cur_tokens += tok[i]
    if cur:
        # trailing leftover smaller than B_min: merge into the previous chunk when it fits
        if groups and cur_tokens < cfg.b_min and sum(tok[j] for j in groups[-1]) + cur_tokens <= cfg.b_max * 1.3:
            groups[-1].extend(cur)
        else:
            groups.append(cur)
    return groups


def contextual_text(title: str, section: str, text: str, cfg: ChunkingConfig) -> str:
    """The text that is embedded and lexically indexed for a chunk: 'Title — Section\ntext'."""
    head = _header(title, section) if cfg.contextual_header else ""
    return f"{head}\n{text}" if head else text


def _header(title: str, section: str) -> str:
    h = title.strip()
    if section:
        h = f"{h} — {section}" if h else section
    return h


def process_document(
    doc_id: str,
    tenant_id: str,
    raw_text: str,
    embed_fn,
    cfg: ChunkingConfig | None = None,
    dedup_index: DedupIndex | None = None,
    metadata: dict | None = None,
    title: str = "",
    created_at: float = 0.0,
    author_user_id: str | None = None,
    external_id: str | None = None,
    allow_non_english: bool = False,
) -> ChunkingResult:
    """Full tab-1 pipeline for one document. Raises `IngestError` for input that must
    not be processed (empty / too short / non-English). A duplicate returns a
    Document with `duplicate_of` set and no chunks (it is linked, not re-embedded)."""
    cfg = cfg or ChunkingConfig()
    warnings: list[str] = []
    raw_text = raw_text or ""
    if not raw_text.strip():
        raise IngestError("empty", "The document has no text.")

    cleaned = clean_markup(raw_text)
    normalized = normalize_text(cleaned)
    if len(normalized) > cfg.max_chars:
        normalized = normalized[: cfg.max_chars]
        cut = normalized.rfind("\n")
        if cut > cfg.max_chars * 0.9:
            normalized = normalized[:cut]
        warnings.append(f"Text truncated to {cfg.max_chars:,} characters.")

    n_tokens_total = token_count(normalized)
    if n_tokens_total < cfg.min_tokens:
        raise IngestError("too_short", f"Only {n_tokens_total} tokens of text; need at least {cfg.min_tokens}.")

    language, _conf = detect_language(normalized)
    if language != "en" and not allow_non_english:
        raise IngestError(
            "unsupported_language",
            "This looks like non-English text. The encoder is English-only, so ingesting it would "
            "pollute the topic space; it was rejected.",
        )

    title = (title or "").strip()
    meta = dict(metadata or {})
    doc = Document(
        id=doc_id, tenant_id=tenant_id, text=normalized, raw_text=raw_text, title=title,
        content_hash=content_hash(normalized), language=language, created_at=created_at,
        author_user_id=author_user_id, external_id=external_id, metadata=meta,
        n_tokens=n_tokens_total,
    )

    if dedup_index is not None:
        dup_of, jaccard, sig, chash = dedup_index.check(doc_id, normalized)
        doc.content_hash, doc.minhash, doc.duplicate_score = chash, sig, jaccard
        if dup_of is not None:
            doc.duplicate_of = dup_of
            return ChunkingResult(document=doc, sentences=[], chunks=[], warnings=warnings)

    # ---- structure -> blocks (paragraphs tagged with their heading path) ----------------
    structured = has_structure(normalized)
    line_mode = structured or _looks_like_ugc(normalized)
    blocks = _parse(normalized, line_mode)

    # ---- sentences (one batch embed for the whole document) -----------------------------
    sent_texts: list[str] = []
    sent_block: list[int] = []
    for bi, blk in enumerate(blocks):
        for s in segment_sentences(blk.text, is_ugc=False):
            sent_texts.append(s)
            sent_block.append(bi)
    if not sent_texts:
        raise IngestError("empty", "No sentences could be extracted from the text.")
    embeddings = embed_fn(sent_texts)
    sentences = [
        Sentence(id=f"{doc_id}-s{i}", tenant_id=tenant_id, document_id=doc_id, chunk_id=None, text=t, order=i,
                 token_count=token_count(t), embedding=embeddings[i])
        for i, t in enumerate(sent_texts)
    ]
    doc.n_sentences = len(sentences)

    first_section = blocks[0].section if blocks else ""
    chunks: list[Chunk] = []

    def make_chunk(idx_list: list[int], section: str) -> Chunk:
        order = len(chunks)
        cid = f"{doc_id}-c{order}"
        text = " ".join(sentences[i].text for i in idx_list)
        head = _header(title, section) if cfg.contextual_header else ""
        embed_text = f"{head}\n{text}" if head else text
        ch = Chunk(id=cid, tenant_id=tenant_id, document_id=doc_id, text=text, order=order,
                   sentence_ids=[sentences[i].id for i in idx_list], token_count=token_count(text),
                   section=section, embed_text=embed_text,
                   text_hash=hashlib.sha1(embed_text.encode()).hexdigest())
        for i in idx_list:
            sentences[i].chunk_id = cid
        return ch

    # Short-text rule (step 4): below short_text_max_tokens the whole document is one chunk.
    if n_tokens_total <= cfg.short_text_max_tokens:
        chunks.append(make_chunk(list(range(len(sentences))), first_section))
    else:
        # runs = maximal consecutive sentence ranges sharing one section
        runs: list[tuple[str, list[int]]] = []
        for i, bi in enumerate(sent_block):
            sec = blocks[bi].section
            if runs and runs[-1][0] == sec:
                runs[-1][1].append(i)
            else:
                runs.append((sec, [i]))
        for section, idxs in runs:
            tok = [sentences[i].token_count for i in idxs]
            para = [sent_block[i] for i in idxs]
            emb = embeddings[idxs]
            cuts = _semantic_cut_points(emb, cfg.lam)
            groups = _pack_run(tok, para, cuts, cfg)
            prev_tail: list[int] = []
            for g in groups:
                members = [idxs[j] for j in g]
                if prev_tail and cfg.overlap_sentences > 0:
                    members = prev_tail + members
                chunks.append(make_chunk(members, section))
                prev_tail = members[-cfg.overlap_sentences:] if cfg.overlap_sentences > 0 else []
        chunks = _merge_tiny(chunks, sentences, cfg, make_chunk, title)

    doc.chunk_ids = [c.id for c in chunks]
    return ChunkingResult(document=doc, sentences=sentences, chunks=chunks, warnings=warnings)


def _parse(text: str, line_mode: bool) -> list[Block]:
    """Blocks = paragraphs with their heading path. In `line_mode` (structured text such
    as Wikipedia extracts, or UGC) every non-empty line is its own paragraph."""
    from .text_utils import _HEADING_RE  # local import: private helper shared within the package

    blocks: list[Block] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        if buf:
            para = " ".join(x.strip() for x in buf if x.strip())
            if para:
                blocks.append(Block(text=para, section=" > ".join(h for _, h in path)))
            buf.clear()

    for line in text.split("\n"):
        if not line.strip():
            flush()
            continue
        m = _HEADING_RE.match(line)
        if m:
            flush()
            level, ttl = len(m.group(1)), m.group(2).strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, ttl))
            continue
        buf.append(line)
        if line_mode:
            flush()
    flush()
    return blocks


def _merge_tiny(chunks: list[Chunk], sentences: list[Sentence], cfg: ChunkingConfig, make_chunk, title: str):
    """Rule 6: a chunk smaller than B_min/2 tokens (typically a one-line section) is merged into
    its predecessor when the result still fits; the merged chunk keeps both section labels."""
    if len(chunks) < 2:
        return chunks
    sent_by_id = {s.id: s for s in sentences}
    out: list[Chunk] = []
    for ch in chunks:
        if out and ch.token_count < cfg.b_min // 2 and out[-1].token_count + ch.token_count <= cfg.b_max * 1.3:
            prev = out[-1]
            ids = prev.sentence_ids + [s for s in ch.sentence_ids if s not in prev.sentence_ids]
            section = prev.section if ch.section == prev.section else f"{prev.section} / {ch.section}".strip(" /")
            text = " ".join(sent_by_id[i].text for i in ids)
            head = _header(title, section) if cfg.contextual_header else ""
            embed_text = f"{head}\n{text}" if head else text
            prev.text, prev.sentence_ids, prev.section = text, ids, section
            prev.token_count, prev.embed_text = token_count(text), embed_text
            prev.text_hash = hashlib.sha1(embed_text.encode()).hexdigest()
            for i in ids:
                sent_by_id[i].chunk_id = prev.id
        else:
            out.append(ch)
    for k, ch in enumerate(out):  # renumber to keep ids contiguous
        old = ch.id
        new = f"{ch.document_id}-c{k}"
        if old != new:
            ch.id, ch.order = new, k
            for sid in ch.sentence_ids:
                if sent_by_id[sid].chunk_id == old:
                    sent_by_id[sid].chunk_id = new
        ch.order = k
    return out
