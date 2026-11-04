"""Tests for the dataset loader's newsgroup-cleaning step, which fixed a
real issue found during integration testing: raw Usenet headers/quotes
fragmented topic discovery into hundreds of spurious single-line clusters."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from load_datasets import _clean_newsgroup_text

RAW_WITH_HEADERS_AND_QUOTES = """From: someone@example.com (Someone)
Subject: Re: a topic
Organization: Example Corp
Lines: 10

In article <123@example.com>, other@example.com writes:
> This is quoted text from a previous message that should be removed.
> So should this line.

My actual reply content goes here and should survive cleaning intact.
It has more than one sentence so chunking still has something to do.

--
Someone's sig line
Example Corp, Somewhere
"""


def test_headers_are_removed():
    cleaned = _clean_newsgroup_text(RAW_WITH_HEADERS_AND_QUOTES)
    assert "From:" not in cleaned
    assert "Subject:" not in cleaned
    assert "Organization:" not in cleaned
    assert "Lines:" not in cleaned


def test_quoted_lines_are_removed():
    cleaned = _clean_newsgroup_text(RAW_WITH_HEADERS_AND_QUOTES)
    assert "quoted text" not in cleaned


def test_signature_block_is_removed():
    cleaned = _clean_newsgroup_text(RAW_WITH_HEADERS_AND_QUOTES)
    assert "sig line" not in cleaned


def test_actual_content_survives():
    cleaned = _clean_newsgroup_text(RAW_WITH_HEADERS_AND_QUOTES)
    assert "actual reply content" in cleaned


def test_empty_input_returns_empty():
    assert _clean_newsgroup_text("") == ""


def test_pure_header_and_quote_post_cleans_to_near_empty():
    text = "From: a@b.com\nSubject: Re: x\n\n> quoted only\n> more quotes\n"
    cleaned = _clean_newsgroup_text(text)
    assert cleaned == ""
