"""Step 2 of tab 1: rule-based sentence segmentation.

Handles abbreviations, decimals, quotes/ellipses for edited text, plus the
user-generated-content rules the spec calls out: line breaks count as
boundaries, emoji runs / "!!!" end sentences, and very long unpunctuated
runs are cut at ~60 tokens on the nearest conjunction or comma.
"""
from __future__ import annotations

import re

from .text_utils import tokenize

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc",
    "ltd", "co", "corp", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri",
    "sat", "sun", "e.g", "i.e", "u.s", "u.k", "a.m", "p.m", "no", "vol",
    "fig", "approx", "al", "eq", "eqs", "sec", "ref", "refs", "cf", "ca", "resp", "ed", "eds", "ch",
    "pp", "dept", "est", "gen", "gov", "lt", "col", "sgt", "rev", "hon", "rd", "ave", "ph.d",
}

_SENTENCE_END_RE = re.compile(r'([.!?]+["\')\]]*|[…])(\s+|$)')
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F000-\U0001F0FF\U00002600-\U000026FF]+"
)
_WORD_RE = re.compile(r"[A-Za-z]+")
_LONG_RUN_CUT_TOKENS = 60
_CONJUNCTIONS = {"and", "but", "or", "so", "because", "which", "that"}


def _is_abbreviation(word_before_period: str) -> bool:
    w = word_before_period.lower().rstrip(".")
    return w in _ABBREVIATIONS or (len(w) == 1 and w.isalpha())  # single initials: "J. Smith"


def _looks_like_decimal(text: str, period_idx: int) -> bool:
    before = text[max(0, period_idx - 1) : period_idx]
    after = text[period_idx + 1 : period_idx + 2]
    return before.isdigit() and after.isdigit()


def _split_on_ugc_signals(line: str) -> list[str]:
    """Emoji runs and repeated !!! / ??? act as sentence boundaries even
    without trailing whitespace, which matters for compressed UGC text."""
    parts = []
    last = 0
    for m in re.finditer(r"(!{2,}|\?{2,}|[\U0001F300-\U0001FAFF]+)", line):
        end = m.end()
        parts.append(line[last:end])
        last = end
    parts.append(line[last:])
    return [p for p in parts if p.strip()]


def _cut_long_unpunctuated_run(sentence: str) -> list[str]:
    tokens = tokenize(sentence)
    if len(tokens) <= _LONG_RUN_CUT_TOKENS:
        return [sentence]
    # find a comma or conjunction near the cut point to split on
    words = sentence.split(" ")
    out = []
    buf = []
    count = 0
    for w in words:
        buf.append(w)
        count += 1
        bare = w.strip(",.;").lower()
        if count >= _LONG_RUN_CUT_TOKENS and (w.endswith(",") or bare in _CONJUNCTIONS):
            out.append(" ".join(buf).strip())
            buf = []
            count = 0
    if buf:
        out.append(" ".join(buf).strip())
    out = [s for s in out if s] or [sentence]
    # hard fallback: a run with no comma/conjunction near the cut point (e.g. a pasted
    # token stream or a table) would otherwise stay one giant "sentence" that no chunk
    # budget can split and that the encoder silently truncates.
    final: list[str] = []
    for piece in out:
        words2 = piece.split(" ")
        if len(words2) > 2 * _LONG_RUN_CUT_TOKENS:
            final.extend(" ".join(words2[i : i + _LONG_RUN_CUT_TOKENS]) for i in range(0, len(words2), _LONG_RUN_CUT_TOKENS))
        else:
            final.append(piece)
    return final


def segment_sentences(text: str, is_ugc: bool = False) -> list[str]:
    """Segment one paragraph (already split on blank lines upstream) into
    sentences. For UGC, each raw line break is itself a boundary first."""
    lines = text.split("\n") if is_ugc else [text]
    sentences: list[str] = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        pieces = _split_on_ugc_signals(line) if is_ugc else [line]

        for piece in pieces:
            spans = []
            last = 0
            for m in _SENTENCE_END_RE.finditer(piece):
                period_idx = m.start()
                if piece[period_idx] == "." and not piece[period_idx : period_idx + 1] == "…":
                    word_before = re.search(r"(\S+)$", piece[:period_idx] + ".")
                    word = word_before.group(1) if word_before else ""
                    if _is_abbreviation(word) or _looks_like_decimal(piece, period_idx):
                        continue
                end = m.end()
                spans.append(piece[last:end].strip())
                last = end
            tail = piece[last:].strip()
            if tail:
                spans.append(tail)
            sentences.extend(s for s in spans if s)

    final: list[str] = []
    for s in sentences:
        final.extend(_cut_long_unpunctuated_run(s))
    return final
