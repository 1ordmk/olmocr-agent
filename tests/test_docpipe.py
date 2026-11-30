"""Tests for the local document pipeline in `docpipe/`.

These exercise the real code paths: a PDF is built in memory, read back
through the text-layer tier, rasterised and read back through the OCR tier,
chunked, indexed and searched. Nothing is mocked.

    .venv/bin/python -m pytest tests/test_docpipe.py -v
"""

from __future__ import annotations

import pymupdf as fitz
import numpy as np
import pytest

from docpipe import config
from docpipe.chunk import Chunker, approx_tokens
from docpipe.extract import Page, extract_document, tesseract_available
from docpipe.index import HashingEmbedder, build_index

PARAGRAPH = (
    "The quarterly review covered three areas of the business. "
    "Revenue rose against the prior period while costs held flat. "
    "The board asked for a follow-up on supplier concentration. "
)
MARKER = "The pangolin reconciliation ran on the fourteenth of March."


def make_pdf(paragraphs: list[str], marker_on_page: int | None = None) -> bytes:
    doc = fitz.open()
    for i, body in enumerate(paragraphs):
        page = doc.new_page()
        text = body if marker_on_page != i else f"{body}\n\n{MARKER}"
        page.insert_textbox(
            fitz.Rect(56, 56, 540, 740), text, fontsize=11, fontname="helv"
        )
    return doc.tobytes()


def fake_page(text: str, tables: list[str] | None = None) -> Page:
    return Page(
        page_num=1,
        text=text,
        tables=tables or [],
        method="text-layer",
        ocr_confidence=None,
        seconds=0.0,
    )


# ------------------------------------------------------------------ extract


def test_text_layer_is_preferred_and_exact():
    data = make_pdf([PARAGRAPH * 3])
    doc = extract_document(data, "t.pdf")

    assert len(doc.pages) == 1
    page = doc.pages[0]
    assert page.method == "text-layer"
    assert page.ocr_confidence is None
    assert "supplier concentration" in page.text
    assert page.page_num == 1  # 1-based, as a reader would cite it


def test_blank_page_is_not_silently_dropped():
    data = make_pdf([""])
    doc = extract_document(data, "blank.pdf", allow_ocr=False)
    assert len(doc.pages) == 1
    assert doc.pages[0].method in ("empty", "ocr")


def test_max_pages_is_respected():
    data = make_pdf([PARAGRAPH] * 5)
    doc = extract_document(data, "t.pdf", max_pages=2)
    assert len(doc.pages) == 2
    assert doc.n_pages_total == 5


@pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")
def test_ocr_tier_reads_a_page_with_no_text_layer():
    from docpipe.evaluate import rasterise_to_pdf

    scanned = rasterise_to_pdf(make_pdf([PARAGRAPH * 2]), dpi=200)
    doc = extract_document(scanned, "scan.pdf", workers=1)

    page = doc.pages[0]
    assert page.method == "ocr"
    assert page.ocr_confidence is not None and page.ocr_confidence > 0
    # OCR is not exact; a distinctive word surviving is the signal that the
    # tier ran and produced usable text.
    assert "quarterly" in page.text.lower()


# -------------------------------------------------------------------- chunk


def test_no_chunk_exceeds_the_encoder_ceiling():
    """The ceiling is the whole reason the target is what it is.

    A chunk past the encoder window is embedded only in part, while still
    looking complete to everything downstream.
    """
    chunker = Chunker(count_tokens=approx_tokens, ceiling=config.EMBED_MAX_TOKENS)
    chunks = chunker.chunk_page(fake_page(PARAGRAPH * 60), "doc", 0)

    assert chunks
    for chunk in chunks:
        assert chunk.n_tokens <= config.EMBED_MAX_TOKENS


def test_chunks_overlap_so_boundaries_are_not_lost():
    chunker = Chunker(count_tokens=approx_tokens)
    chunks = [c for c in chunker.chunk_page(fake_page(PARAGRAPH * 40), "doc", 0)
              if c.kind == "prose"]

    assert len(chunks) > 1
    shared = 0
    for a, b in zip(chunks, chunks[1:]):
        tail = " ".join(a.text.split()[-8:])
        if tail and tail in b.text:
            shared += 1
    assert shared >= len(chunks) - 2  # allow the last boundary to differ


def test_a_long_sentence_still_gets_split():
    """OCR output often loses punctuation, leaving one enormous 'sentence'."""
    chunker = Chunker(count_tokens=approx_tokens)
    runon = "word " * 4000
    chunks = chunker.chunk_document_pages([fake_page(runon)], "doc")
    assert all(c.n_tokens <= config.EMBED_MAX_TOKENS for c in chunks)


def test_a_table_is_one_chunk_and_keeps_its_header():
    table = "\n".join(
        ["| Quarter | Revenue |", "|---|---|"]
        + [f"| Q{i} | {i * 100} |" for i in range(1, 6)]
    )
    chunker = Chunker(count_tokens=approx_tokens)
    chunks = chunker.chunk_page(fake_page("Some prose.", [table]), "doc", 0)

    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1
    assert "Quarter" in tables[0].text and "Q5" in tables[0].text


def test_an_oversized_table_repeats_its_header_in_every_piece():
    rows = [f"| Q{i} | {i * 100} |" for i in range(1, 400)]
    table = "\n".join(["| Quarter | Revenue |", "|---|---|"] + rows)
    chunker = Chunker(count_tokens=approx_tokens, ceiling=200)
    chunks = [c for c in chunker.chunk_page(fake_page("", [table]), "doc", 0)
              if c.kind == "table"]

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith("| Quarter | Revenue |")


def test_chunks_carry_the_page_number_that_citations_depend_on():
    data = make_pdf([PARAGRAPH * 4, PARAGRAPH * 4, PARAGRAPH * 4])
    doc = extract_document(data, "t.pdf")
    chunks = Chunker(count_tokens=approx_tokens).chunk_document(doc)

    assert {c.page_num for c in chunks} == {1, 2, 3}
    assert all(c.citation.startswith("p. ") for c in chunks)


# -------------------------------------------------------------------- index


def test_retrieval_finds_the_page_holding_the_answer():
    data = make_pdf([PARAGRAPH * 4] * 4, marker_on_page=2)
    doc = extract_document(data, "t.pdf")
    embedder = HashingEmbedder()
    chunks = Chunker(count_tokens=embedder.count_tokens).chunk_document(doc)
    index = build_index(chunks, embedder)

    hits = index.search("pangolin reconciliation", k=3)
    assert hits
    assert hits[0].chunk.page_num == 3  # 0-based page 2 is page 3 to a reader
    assert "pangolin" in hits[0].chunk.text.lower()


def test_vectors_are_normalised_so_scores_are_cosines():
    embedder = HashingEmbedder()
    chunks = Chunker(count_tokens=embedder.count_tokens).chunk_page(
        fake_page(PARAGRAPH * 10), "doc", 0
    )
    index = build_index(chunks, embedder)
    norms = np.linalg.norm(index.vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_empty_index_returns_nothing_rather_than_raising():
    index = build_index([], HashingEmbedder())
    assert index.search("anything") == []


# ------------------------------------------------------------------ prompt


def test_the_prompt_carries_page_numbers_and_ocr_warnings():
    from docpipe.answer import build_prompt
    from docpipe.index import Hit

    page = Page(page_num=7, text="x", tables=[], method="ocr",
                ocr_confidence=55.0, seconds=0.1)
    chunk = Chunker(count_tokens=approx_tokens).chunk_page(page, "doc", 0)[0]
    prompt = build_prompt("what does it say?", [Hit(chunk, 0.9)])

    assert "(p. 7" in prompt
    assert "OCR" in prompt
    assert "what does it say?" in prompt


# ------------------------------------------- the invariant, against the real
#                                              tokenizer rather than the estimate


def _real_embedder():
    try:
        from docpipe.index import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder()
    except Exception:
        return None


@pytest.mark.skipif(_real_embedder() is None, reason="embedding model unavailable")
def test_no_chunk_exceeds_the_window_under_the_models_own_tokenizer():
    """The approximation in approx_tokens() is not what the model sees.

    This is the check that matters: re-tokenise every finished chunk with the
    encoder's tokenizer and confirm none of them would be truncated.
    """
    embedder = _real_embedder()
    data = make_pdf([PARAGRAPH * 12] * 3)
    doc = extract_document(data, "t.pdf")
    chunks = Chunker(
        count_tokens=embedder.count_tokens, ceiling=embedder.max_tokens
    ).chunk_document(doc)

    assert chunks
    for chunk in chunks:
        real = len(embedder.model.tokenizer.encode(chunk.text, add_special_tokens=False))
        assert real <= embedder.max_tokens, (
            f"chunk {chunk.chunk_id} on page {chunk.page_num} is {real} tokens, "
            f"over the {embedder.max_tokens}-token window"
        )
