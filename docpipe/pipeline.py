"""The whole path, end to end, plus the cache that makes the second run free.

    bytes -> extract -> chunk -> embed -> index -> (ask) -> answer

Cache entries are keyed by the sha256 of the file bytes and tagged with the
settings they were built under, so changing the chunk size or the embedding
model invalidates them instead of silently serving a stale index.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config
from .chunk import Chunk, Chunker
from .extract import Document, doc_id_for, extract_document
from .index import Embedder, Index, build_index, load_embedder


@dataclass
class Processed:
    document: Document
    index: Index
    from_cache: bool = False
    timings: dict = field(default_factory=dict)

    @property
    def chunks(self) -> list[Chunk]:
        return self.index.chunks

    def summary(self) -> dict:
        doc = self.document
        ocr = doc.ocr_pages
        return {
            "filename": doc.filename,
            "doc_id": doc.doc_id[:12],
            "pages_in_file": doc.n_pages_total,
            "pages_processed": len(doc.pages),
            "pages_from_text_layer": len(doc.pages) - len(ocr),
            "pages_ocrd": len(ocr),
            "low_confidence_pages": doc.low_confidence_pages,
            "chunks": len(self.chunks),
            "tables": sum(1 for c in self.chunks if c.kind == "table"),
            "characters": sum(len(p.text) for p in doc.pages),
            "embedder": self.index.embedder.name,
            "from_cache": self.from_cache,
            **self.timings,
        }


# ----------------------------------------------------------------- the cache


def entry_dir(doc_id: str) -> Path:
    return config.CACHE_DIR / doc_id


def cache_load(doc_id: str, embedder: Embedder) -> Processed | None:
    directory = entry_dir(doc_id)
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text())
        if meta.get("signature") != config.cache_signature():
            return None
        if meta.get("embedder") != embedder.name:
            return None
        document = Document.from_dict(json.loads((directory / "document.json").read_text()))
        index = Index.load(directory, embedder)
    except Exception:
        return None
    return Processed(document=document, index=index, from_cache=True, timings=meta.get("timings", {}))


def cache_save(processed: Processed) -> None:
    directory = entry_dir(processed.document.doc_id)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "document.json").write_text(
        json.dumps(processed.document.to_dict(), ensure_ascii=False)
    )
    processed.index.save(directory)
    (directory / "meta.json").write_text(
        json.dumps(
            {
                "signature": config.cache_signature(),
                "embedder": processed.index.embedder.name,
                "filename": processed.document.filename,
                "timings": processed.timings,
                "saved_at": time.time(),
            }
        )
    )


def cache_clear() -> int:
    if not config.CACHE_DIR.exists():
        return 0
    n = sum(1 for _ in config.CACHE_DIR.iterdir())
    shutil.rmtree(config.CACHE_DIR)
    return n


def cache_entries() -> list[dict]:
    if not config.CACHE_DIR.exists():
        return []
    out = []
    for d in sorted(config.CACHE_DIR.iterdir()):
        meta = d / "meta.json"
        if meta.exists():
            try:
                info = json.loads(meta.read_text())
                info["doc_id"] = d.name[:12]
                info["size_mb"] = round(
                    sum(f.stat().st_size for f in d.iterdir()) / 1e6, 2
                )
                out.append(info)
            except Exception:
                continue
    return out


# --------------------------------------------------------------- the driver


def process(
    data: bytes,
    filename: str,
    embedder: Embedder | None = None,
    max_pages: int | None = None,
    dpi: int = config.OCR_DPI,
    tess_config: str = config.TESSERACT_CONFIG,
    workers: int = config.MAX_WORKERS,
    allow_ocr: bool = True,
    use_cache: bool = True,
    progress: Callable[[str, float], None] | None = None,
) -> Processed:
    """Take a PDF's bytes and return a searchable document."""
    embedder = embedder or load_embedder()
    doc_id = doc_id_for(data)

    if use_cache:
        cached = cache_load(doc_id, embedder)
        if cached is not None:
            if progress:
                progress("loaded from cache", 1.0)
            return cached

    timings: dict = {}

    if progress:
        progress("extracting text", 0.05)
    t0 = time.perf_counter()
    document = extract_document(
        data,
        filename,
        max_pages=max_pages,
        dpi=dpi,
        tess_config=tess_config,
        workers=workers,
        allow_ocr=allow_ocr,
    )
    timings["extract_seconds"] = round(time.perf_counter() - t0, 2)

    if progress:
        progress("chunking", 0.55)
    t0 = time.perf_counter()
    # Chunk against the encoder's own tokenizer, so the ceiling is enforced on
    # the count the model will actually see.
    chunker = Chunker(count_tokens=embedder.count_tokens, ceiling=embedder.max_tokens)
    chunks = chunker.chunk_document(document)
    timings["chunk_seconds"] = round(time.perf_counter() - t0, 2)

    if progress:
        progress("embedding", 0.7)
    t0 = time.perf_counter()
    index = build_index(chunks, embedder)
    timings["embed_seconds"] = round(time.perf_counter() - t0, 2)
    timings["total_seconds"] = round(sum(timings.values()), 2)

    processed = Processed(document=document, index=index, timings=timings)

    if use_cache:
        try:
            cache_save(processed)
        except Exception:
            pass  # a cache failure must never cost the user their result

    if progress:
        progress("done", 1.0)
    return processed


def process_path(path: str | Path, **kwargs) -> Processed:
    path = Path(path)
    return process(path.read_bytes(), path.name, **kwargs)
