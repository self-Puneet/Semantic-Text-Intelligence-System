"""Tokenisation helper shared by every module.

A real subword tokenizer is unnecessary for this project's purposes; a
whitespace/punctuation word tokenizer is a stable, dependency-free proxy for
"tokens" and is used consistently everywhere a token count is needed, so
B_min/B_max and chunk-size statistics are comparable across the pipeline.
"""
from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[’'][A-Za-z]+)?|[^\sA-Za-z0-9]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def token_count(text: str) -> int:
    return len(tokenize(text))


def normalize_text(text: str) -> str:
    """NFC normalise, collapse whitespace. Markup reduction happens upstream
    per-source (tab 1, step 1) since it depends on the source format."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # collapse runs of spaces/tabs but keep paragraph breaks (blank lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text)]
    return [p for p in paras if p]
