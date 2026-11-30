"""Every tunable number in one place.

The values here are the ones documented in the project README, so that a number
quoted in conversation can be traced to the line of code that uses it.
"""

from pathlib import Path

# ---------------------------------------------------------------- extraction
OCR_DPI = 300
"""Raster resolution for scanned pages.

Tesseract's accuracy degrades sharply below ~200 DPI for 10pt body text, while
400+ roughly triples runtime for little gain.
"""

TEXT_LAYER_MIN_CHARS = 100
"""A page yielding fewer extractable characters than this is treated as scanned.

Running OCR over a born-digital page makes the output worse, not better, so the
text layer is always preferred when there is one.
"""

TESSERACT_CONFIG = "--oem 3 --psm 6"
"""LSTM engine, "uniform block of text" segmentation.

--psm 3 (automatic page segmentation) is the alternative for mixed layouts; it
is exposed in the UI.
"""

LOW_CONFIDENCE = 70.0
"""Mean Tesseract word confidence below which a page is flagged in the UI."""

TABLE_OVERLAP_RATIO = 0.5
"""A text block with more than this fraction of its area inside a detected
table is dropped from the prose flow, because the table is captured separately."""

MAX_WORKERS = 8
"""Processes used for the OCR tier. Tesseract is CPU-bound; leaving cores free
keeps the UI responsive."""

# ----------------------------------------------------------------- embedding
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
EMBED_MAX_TOKENS = 512
"""The encoder's context window. Anything longer is silently truncated by the
model, so it is the hard ceiling for chunk size."""

# ------------------------------------------------------------------ chunking
CHUNK_TARGET_TOKENS = 400
"""Target chunk size. Below EMBED_MAX_TOKENS with room for the overlap."""

CHUNK_OVERLAP_TOKENS = 80
"""20% overlap, so a sentence spanning a boundary still appears whole somewhere."""

CHUNK_MIN_TOKENS = 50
"""Chunks smaller than this are merged forward, so a stray heading is not its
own index entry."""

# ----------------------------------------------------------------- retrieval
TOP_K = 5
"""Chunks fed to the model: 5 x 400 tokens = 2,000 tokens of context."""

RRF_K = 60
"""Reciprocal-rank-fusion constant for blending dense and BM25 rankings."""

USE_HYBRID = True
"""Blend BM25 with dense retrieval. BM25 catches exact tokens (names, figures,
section numbers) that embeddings smooth over."""

# ------------------------------------------------------------------- answers
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"

NUM_CTX = 8192
"""Set explicitly. Ollama's default context is small (2048 in older builds,
4096 in newer) and silently truncates the prompt from the front, which would
drop retrieved context without raising an error."""

NUM_PREDICT = 512
TEMPERATURE = 0.1

# --------------------------------------------------------------------- cache
CACHE_DIR = Path.home() / ".cache" / "olmocr-agent"
"""Keyed by the sha256 of the file bytes, so reopening a processed document is
instant. Invalidated when the model or chunking parameters change."""


def cache_signature() -> str:
    """Identifies the settings a cache entry was built under."""
    return (
        f"{EMBED_MODEL}|{CHUNK_TARGET_TOKENS}|{CHUNK_OVERLAP_TOKENS}"
        f"|{CHUNK_MIN_TOKENS}|{OCR_DPI}|{TESSERACT_CONFIG}"
    )
