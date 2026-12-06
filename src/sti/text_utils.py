"""Text helpers shared by every module: tokenisation, normalisation, markup
reduction, structure (heading) parsing and a cheap language check.

A real subword tokenizer is unnecessary for chunk budgeting; a word/punctuation
regex tokenizer is a stable, dependency-free proxy used *consistently* so that
B_min / B_max and chunk-size statistics are comparable across the pipeline.
(`b_max` is set below the encoder window to leave room for the ~1.3x
wordpiece expansion -- see config.ChunkingConfig.)
"""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[’'][A-Za-z]+)?|[^\sA-Za-z0-9]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def token_count(text: str) -> int:
    return len(tokenize(text))


# --------------------------------------------------------------- markup

_TAG_RE = re.compile(r"<[^>]{1,200}>")
_SCRIPT_RE = re.compile(r"<(script|style)\b.*?</\1>", re.I | re.S)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)\s]+\)")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\")\]]+", re.I)
_ZERO_WIDTH_RE = re.compile("[​‌‍⁠﻿­]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MD_EMPH_RE = re.compile(r"(\*\*|__)(.+?)\1")
_BLOCK_TAG_RE = re.compile(r"</?(p|div|br|li|ul|ol|h[1-6]|tr|table|section|article)\b[^>]*>", re.I)


def clean_markup(text: str) -> str:
    """Reduce markup to plain text while keeping structure markers (tab 1, step 2):
    HTML block tags become paragraph breaks, <h1-6> become '#' headings, markdown
    links keep their anchor text, bare URLs are dropped (they are noise for
    embeddings and would pollute BM25), zero-width / control characters vanish."""
    if not text:
        return ""
    text = _SCRIPT_RE.sub(" ", text)
    text = re.sub(r"<h([1-6])\b[^>]*>(.*?)</h\1>", lambda m: "\n\n" + "#" * int(m.group(1)) + " " + m.group(2) + "\n\n",
                  text, flags=re.I | re.S)
    text = _BLOCK_TAG_RE.sub("\n\n", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub(" ", text)
    text = _MD_EMPH_RE.sub(r"\2", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _CONTROL_RE.sub(" ", text)
    return text


def normalize_text(text: str) -> str:
    """NFC normalise, collapse whitespace but keep paragraph breaks (blank lines)."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text)]
    return [p for p in paras if p]


# ------------------------------------------------------------ structure

_HEADING_RE = re.compile(r"^(#{1,6})\s+(\S.*?)\s*#*\s*$")


@dataclass
class Block:
    """One paragraph of text plus the heading path it sits under."""

    text: str
    section: str  # "Intro > Subsection" ; "" before the first heading
    level: int = 0


def parse_blocks(text: str) -> list[Block]:
    """Split normalised text into paragraph blocks annotated with their heading
    path. A line like '## Applications' is a heading; the heading text itself is
    not emitted as body text (it is carried as chunk `section` context and is never
    crossed by a chunk -- tab 1: "never crossing a heading")."""
    blocks: list[Block] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        if buf:
            para = " ".join(s.strip() for s in buf if s.strip())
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
            level, title = len(m.group(1)), m.group(2).strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, title))
            continue
        buf.append(line)
    flush()
    return blocks


def has_structure(text: str) -> bool:
    return any(_HEADING_RE.match(l) for l in text.split("\n"))


# -------------------------------------------------------------- language

_EN_STOP = {
    "the", "of", "and", "to", "in", "a", "is", "that", "for", "it", "as", "with", "was", "on", "are", "by", "this", "be",
    "from", "or", "an", "which", "at", "not", "we", "can", "have", "has", "their", "these", "also", "such", "our", "than",
    "more", "its", "into", "using", "used", "between", "each", "were", "been", "they", "them", "you", "your", "he", "she",
    "his", "her", "will", "would", "should", "could", "may", "might", "when", "while", "if", "but", "so", "up", "out",
    "all", "any", "some", "no", "do", "does", "how", "what", "who", "where", "why", "there", "then", "than", "about",
    "over", "after", "before", "under", "both", "other", "many", "most", "only", "own", "same", "very", "just", "now",
    "i", "me", "my", "us", "one", "two", "new", "first", "through", "during", "without", "within", "across", "however",
}
# Frequent function words of the languages most likely to be pasted by mistake. If these outweigh English ones the
# document is flagged even when it is written in Latin script (the encoder here is English-only).
_FOREIGN_STOP = {
    "de", "la", "que", "el", "en", "los", "se", "las", "por", "un", "una", "con", "para", "es", "del", "como", "más", "pero",
    "su", "al", "lo", "le", "ya", "este", "sí", "porque", "esta", "entre", "cuando", "muy", "sin", "sobre", "también", "hasta",
    "hay", "donde", "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante",
    "ellos", "esto", "antes", "algunos", "qué", "unos", "yo", "otro", "otras", "otra", "él", "tanto", "esa", "estos", "mucho",
    "le", "les", "des", "du", "et", "est", "qui", "dans", "pour", "pas", "sur", "avec", "ne", "ce", "il", "elle", "nous", "vous",
    "ils", "sont", "une", "au", "aux", "mais", "ou", "où", "comme", "plus", "tout", "cette", "ces", "été", "fait",
    "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "von", "zu", "den", "auch", "auf", "für", "sich", "im",
    "dem", "des", "wie", "aber", "oder", "wird", "werden", "sind", "bei", "nach", "aus", "über", "noch", "nur",
    "che", "di", "il", "un", "per", "non", "sono", "della", "delle", "degli", "nel", "alla", "anche", "più", "come", "questo",
    "os", "as", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "com", "uma", "mais", "não", "são", "foi", "seu", "sua",
}


def detect_language(text: str) -> tuple[str, float]:
    """Cheap, dependency-free English check, good enough to catch the corner case that matters (a Spanish / French /
    German / Hindi / Chinese document hitting an English-only encoder and polluting the topic space).
    Returns (code, confidence); code is 'en' or 'other'. Signals: share of Latin letters among letters; then, for
    Latin text, the share of English function words vs the share of Romance/Germanic function words. Noun-heavy
    English (titles, lists) has few function words, so we only reject when foreign words clearly outweigh English
    ones, or when there is no English function word signal at all in a long-enough sample."""
    sample = text[:4000]
    letters = [c for c in sample if c.isalpha()]
    if len(letters) < 20:
        return "en", 0.0  # too little signal; do not reject on it
    latin = sum(1 for c in letters if c < "ɐ") / len(letters)
    if latin < 0.7:
        return "other", 1.0 - latin
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", sample)]
    if len(words) < 8:
        return "en", 0.0
    en = sum(1 for w in words if w in _EN_STOP) / len(words)
    fo = sum(1 for w in words if w in _FOREIGN_STOP and w not in _EN_STOP) / len(words)
    if fo >= 0.12 and fo > 1.5 * en:
        return "other", min(1.0, fo / 0.3)
    if en < 0.03 and len(words) >= 25:
        return "other", 0.6
    return "en", min(1.0, max(en, 0.05) / 0.3)


def query_looks_foreign(q: str) -> bool:
    """Short-text variant for search queries (detect_language needs >= 8 words). The encoder is English-only, so a
    Spanish query still gets cosine ~0.5 against unrelated English text and would pass the similarity check."""
    letters = [c for c in q if c.isalpha()]
    if len(letters) < 6:
        return False
    if sum(1 for c in letters if c < "ɐ") / len(letters) < 0.7:
        return True
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", q)]
    if len(words) < 3:
        return False
    en = sum(1 for w in words if w in _EN_STOP)
    fo = sum(1 for w in words if w in _FOREIGN_STOP and w not in _EN_STOP)
    accented = any("À" <= c <= "ɏ" for c in letters)
    return en == 0 and (fo >= 2 or (fo >= 1 and accented))


def analysis_text(text: str) -> str:
    """Canonical form for duplicate detection: lowercase, alphanumerics only,
    single spaces -- so cosmetic edits (case, punctuation, whitespace, markup)
    do not defeat near-duplicate detection."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
