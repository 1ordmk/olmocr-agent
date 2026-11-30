"""PDF -> text, one page at a time, by whichever tier the page needs.

Tier 1 is the embedded text layer, read with PyMuPDF. It is exact and costs
nothing. Tier 2 rasterises the page and runs Tesseract, and is only used for
pages that have no usable text layer.

Every page records which tier produced it and, for OCR'd pages, the mean word
confidence, so the caller can tell the user which pages not to trust.
"""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Iterable

import pymupdf as fitz

from . import config


@dataclass
class Page:
    page_num: int                  # 1-based, as a reader would cite it
    text: str                      # prose, tables removed
    tables: list[str]              # each rendered as a markdown table
    method: str                    # "text-layer" | "ocr" | "empty"
    ocr_confidence: float | None   # mean Tesseract word confidence, OCR only
    seconds: float

    @property
    def is_low_confidence(self) -> bool:
        return (
            self.ocr_confidence is not None
            and self.ocr_confidence < config.LOW_CONFIDENCE
        )


@dataclass
class Document:
    doc_id: str                    # sha256 of the file bytes
    filename: str
    n_pages_total: int             # pages in the file
    pages: list[Page] = field(default_factory=list)   # pages processed
    seconds: float = 0.0

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    @property
    def ocr_pages(self) -> list[Page]:
        return [p for p in self.pages if p.method == "ocr"]

    @property
    def low_confidence_pages(self) -> list[int]:
        return [p.page_num for p in self.pages if p.is_low_confidence]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pages"] = [asdict(p) for p in self.pages]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        pages = [Page(**p) for p in d.pop("pages", [])]
        return cls(pages=pages, **d)


def doc_id_for(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------- tables


def _rows_to_markdown(rows: list[list]) -> str:
    """Render an extracted table as markdown, keeping the first row as header."""
    clean = [
        [(str(c).replace("|", "\\|").replace("\n", " ").strip() if c else "") for c in row]
        for row in rows
        if any(c for c in row)
    ]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]
    head, *body = clean
    if not any(head):
        head = [f"col{i + 1}" for i in range(width)]
        body = clean
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def _extract_tables(page) -> tuple[list[str], list[fitz.Rect]]:
    """Markdown for each table on the page, plus the rectangles they occupy."""
    try:
        finder = page.find_tables()
    except Exception:
        return [], []
    tables = getattr(finder, "tables", None) or list(finder)
    md, rects = [], []
    for t in tables:
        try:
            rendered = _rows_to_markdown(t.extract())
        except Exception:
            continue
        if rendered:
            md.append(rendered)
            rects.append(fitz.Rect(t.bbox))
    return md, rects


def _prose_outside(page, table_rects: list[fitz.Rect]) -> str:
    """Page text with blocks that sit inside a detected table removed.

    Without this the table content appears twice: once as a markdown table and
    once flattened into the prose, where the column structure is lost.
    """
    blocks = page.get_text("blocks")
    if not table_rects:
        return "\n".join(b[4] for b in blocks if b[4].strip())

    kept = []
    for b in blocks:
        rect = fitz.Rect(b[:4])
        area = abs(rect) or 1.0
        covered = max(
            (abs(rect & t) for t in table_rects),
            default=0.0,
        )
        if covered / area <= config.TABLE_OVERLAP_RATIO and b[4].strip():
            kept.append(b[4])
    return "\n".join(kept)


# ------------------------------------------------------------------ OCR tier


def _ocr_page_bytes(args: tuple[bytes, int, int, str]) -> tuple[int, str, float]:
    """Rasterise one page and OCR it. Module level so it survives pickling."""
    data, index, dpi, tess_config = args
    import io

    import pytesseract
    from PIL import Image
    from pytesseract import Output

    with fitz.open(stream=data, filetype="pdf") as doc:
        pix = doc[index].get_pixmap(dpi=dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png")))

    text = pytesseract.image_to_string(img, config=tess_config)
    try:
        data_dict = pytesseract.image_to_data(
            img, config=tess_config, output_type=Output.DICT
        )
        confs = [float(c) for c in data_dict.get("conf", []) if float(c) >= 0]
        conf = sum(confs) / len(confs) if confs else 0.0
    except Exception:
        conf = 0.0
    return index, text, conf


def tesseract_available() -> bool:
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def tesseract_languages() -> list[str]:
    try:
        import pytesseract

        return list(pytesseract.get_languages(config=""))
    except Exception:
        return []


# ------------------------------------------------------------------- driver


def extract_document(
    data: bytes,
    filename: str,
    max_pages: int | None = None,
    dpi: int = config.OCR_DPI,
    tess_config: str = config.TESSERACT_CONFIG,
    workers: int = config.MAX_WORKERS,
    allow_ocr: bool = True,
    progress: Callable[[int, int, str], None] | None = None,
) -> Document:
    """Extract a whole PDF, choosing a tier per page.

    `progress(done, total, stage)` is called as pages complete, for the UI.
    """
    started = time.perf_counter()
    doc_id = doc_id_for(data)

    with fitz.open(stream=data, filetype="pdf") as pdf:
        n_total = pdf.page_count
        indices = list(range(n_total))[: max_pages or n_total]

        pages: dict[int, Page] = {}
        needs_ocr: list[int] = []

        for i in indices:
            t0 = time.perf_counter()
            page = pdf[i]
            tables, rects = _extract_tables(page)
            prose = _prose_outside(page, rects)
            has_text = len(prose.strip()) >= config.TEXT_LAYER_MIN_CHARS or bool(tables)

            if has_text:
                pages[i] = Page(
                    page_num=i + 1,
                    text=prose.strip(),
                    tables=tables,
                    method="text-layer",
                    ocr_confidence=None,
                    seconds=time.perf_counter() - t0,
                )
            else:
                needs_ocr.append(i)
            if progress:
                progress(len(pages), len(indices), "text layer")

    if needs_ocr and allow_ocr and tesseract_available():
        jobs = [(data, i, dpi, tess_config) for i in needs_ocr]
        t0 = time.perf_counter()
        # Threads, not processes. pytesseract runs the `tesseract` binary as a
        # subprocess, so the GIL is released for the whole of the expensive
        # part and threads parallelise as well as processes would -- without
        # pickling the PDF to each worker.
        #
        # Processes were the first implementation and were wrong here: on
        # macOS the default start method is spawn, which re-imports __main__
        # in every worker. Under Streamlit, or anywhere __main__ is not an
        # importable file, that raises BrokenProcessPool and OCR dies for the
        # whole document.
        if len(jobs) == 1 or workers <= 1:
            results = [_ocr_page_bytes(j) for j in jobs]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
                results = list(pool.map(_ocr_page_bytes, jobs))
        per_page = (time.perf_counter() - t0) / max(len(jobs), 1)
        for index, text, conf in results:
            pages[index] = Page(
                page_num=index + 1,
                text=text.strip(),
                tables=[],
                method="ocr",
                ocr_confidence=round(conf, 1),
                seconds=round(per_page, 3),
            )
            if progress:
                progress(len(pages), len(indices), "ocr")
    else:
        for index in needs_ocr:
            pages[index] = Page(
                page_num=index + 1,
                text="",
                tables=[],
                method="empty",
                ocr_confidence=None,
                seconds=0.0,
            )

    ordered = [pages[i] for i in sorted(pages)]
    return Document(
        doc_id=doc_id,
        filename=filename,
        n_pages_total=n_total,
        pages=ordered,
        seconds=round(time.perf_counter() - started, 3),
    )


def extract_path(path: str | Path, **kwargs) -> Document:
    path = Path(path)
    return extract_document(path.read_bytes(), path.name, **kwargs)
