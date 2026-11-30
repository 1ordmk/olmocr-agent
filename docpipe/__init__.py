"""A document pipeline that runs on a laptop.

    PDF -> text (text layer, or Tesseract for scans)
        -> chunks sized to the embedding window
        -> vectors
        -> retrieval
        -> a local model that answers with page citations

olmOCR-7B, the vision-language model this repository is forked from, needs a
CUDA GPU with enough VRAM to serve a 7B VLM through vLLM. This package is the
path that works without one. See README.md for where each is appropriate.
"""

from .answer import Answer, answer_stream, ollama_models
from .answer import answer as answer_question  # see the note below
from .chunk import Chunk, Chunker
from .extract import Document, Page, extract_document, extract_path
from .index import Embedder, Hit, Index, build_index, load_embedder
from .pipeline import Processed, cache_clear, cache_entries, process, process_path

# The answering function is exported as `answer_question`, not `answer`:
# binding the name `answer` here would shadow the `docpipe.answer` submodule,
# so `from docpipe import answer` would hand back the function and any
# `answer.ollama_models(...)` would fail with an AttributeError.

__all__ = [
    "Answer", "answer_question", "answer_stream", "ollama_models",
    "Chunk", "Chunker",
    "Document", "Page", "extract_document", "extract_path",
    "Embedder", "Hit", "Index", "build_index", "load_embedder",
    "Processed", "process", "process_path", "cache_clear", "cache_entries",
]

__version__ = "0.1.0"
