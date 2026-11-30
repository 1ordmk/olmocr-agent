"""Measured OCR accuracy, not claimed accuracy.

Hand-typing ground truth for a few pages is the usual way to get a number, and
it is slow enough that it rarely happens. There is a shortcut that costs
nothing and is honest about what it measures:

    take a born-digital PDF, whose text layer IS correct by construction,
    render its pages to images, rebuild an image-only PDF from them,
    run the OCR tier over that, and compare against the original text layer.

What this measures is recognition accuracy on a clean synthetic scan. It is an
optimistic bound: a real scan adds skew, bleed-through, shadows and compression
artefacts that a rasterised page does not have. `degrade=` applies blur, noise
and a slight rotation to close part of that gap, and the result is reported
alongside the clean one. For a number that represents real scans you still need
real scans, and the report says so.
"""

from __future__ import annotations

import io
import math
import random
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import pymupdf as fitz

from . import config
from .extract import extract_document

_WS = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Whitespace and case only.

    Punctuation is kept: dropping it would flatter the score by hiding the
    errors OCR most often makes on commas, hyphens and quotation marks.
    """
    return _WS.sub(" ", text).strip().lower()


@dataclass
class PageScore:
    page_num: int
    cer: float
    wer: float
    ref_chars: int
    hyp_chars: int
    confidence: float | None
    seconds: float


@dataclass
class Report:
    name: str
    condition: str              # "clean scan" | "degraded scan"
    dpi: int
    pages: list[PageScore]
    seconds_total: float
    seconds_per_page: float

    @property
    def cer(self) -> float:
        total = sum(p.ref_chars for p in self.pages) or 1
        return sum(p.cer * p.ref_chars for p in self.pages) / total

    @property
    def wer(self) -> float:
        total = sum(p.ref_chars for p in self.pages) or 1
        return sum(p.wer * p.ref_chars for p in self.pages) / total

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cer"], d["wer"] = round(self.cer, 4), round(self.wer, 4)
        return d


# ------------------------------------------------------- synthetic scanning


def rasterise_to_pdf(
    src: Path | bytes,
    dpi: int = 150,
    degrade: bool = False,
    seed: int = 7,
) -> bytes:
    """Rebuild a PDF as page images, discarding the text layer."""
    from PIL import Image, ImageFilter

    rng = random.Random(seed)
    data = src if isinstance(src, bytes) else Path(src).read_bytes()
    out = fitz.open()

    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")

            if degrade:
                img = img.rotate(rng.uniform(-0.7, 0.7), fillcolor=255, expand=False)
                img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
                px = img.load()
                w, h = img.size
                for _ in range(int(w * h * 0.004)):
                    x, y = rng.randrange(w), rng.randrange(h)
                    px[x, y] = max(0, min(255, px[x, y] + rng.choice((-70, 70))))

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=70 if degrade else 92)
            new = out.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, stream=buf.getvalue())

    return out.tobytes()


# ------------------------------------------------------------------ scoring


def _rates(reference: str, hypothesis: str) -> tuple[float, float]:
    import jiwer

    ref, hyp = normalise(reference), normalise(hypothesis)
    if not ref:
        return (0.0, 0.0) if not hyp else (1.0, 1.0)
    if not hyp:
        return 1.0, 1.0
    return float(jiwer.cer(ref, hyp)), float(jiwer.wer(ref, hyp))


def reference_text(data: bytes, max_pages: int | None = None) -> dict[int, str]:
    """Ground truth: every character the page carries, in reading order.

    Deliberately NOT extract_document()'s page text. That routine pulls tables
    out into a separate markdown field so they are not flattened into the prose,
    while Tesseract transcribes a table as more words in the middle of the page.
    Scoring one against the other counts every table cell as an insertion: it
    reported 24% CER on a scan that is actually at 3.6%, which is a measurement
    artefact, not recognition error.
    """
    out: dict[int, str] = {}
    with fitz.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc):
            if max_pages is not None and i >= max_pages:
                break
            text = page.get_text("text")
            if text.strip():
                out[i + 1] = text
    return out


def benchmark_pdf(
    path: Path,
    dpi: int = 150,
    degrade: bool = False,
    max_pages: int | None = 10,
    workers: int = config.MAX_WORKERS,
) -> Report:
    """Score the OCR tier on a synthetic scan of a born-digital PDF."""
    path = Path(path)
    reference = reference_text(path.read_bytes(), max_pages=max_pages)
    if not reference:
        raise ValueError(
            f"{path.name} has no text layer, so it cannot supply ground truth. "
            "Use a born-digital PDF, or add hand-typed ground truth."
        )

    scanned = rasterise_to_pdf(path.read_bytes(), dpi=dpi, degrade=degrade)
    started = time.perf_counter()
    got = extract_document(
        scanned, path.name, max_pages=max_pages, workers=workers, allow_ocr=True
    )
    elapsed = time.perf_counter() - started

    scores = []
    for page in got.pages:
        if page.page_num not in reference:
            continue
        cer, wer = _rates(reference[page.page_num], page.text)
        scores.append(
            PageScore(
                page_num=page.page_num,
                cer=round(cer, 4),
                wer=round(wer, 4),
                ref_chars=len(reference[page.page_num]),
                hyp_chars=len(page.text),
                confidence=page.ocr_confidence,
                seconds=page.seconds,
            )
        )

    n = max(len(scores), 1)
    return Report(
        name=path.name,
        condition="degraded scan" if degrade else "clean scan",
        dpi=dpi,
        pages=scores,
        seconds_total=round(elapsed, 2),
        seconds_per_page=round(elapsed / n, 2),
    )


def benchmark_suite(
    paths: list[Path],
    dpi: int = 150,
    max_pages: int | None = 5,
    include_degraded: bool = True,
) -> list[Report]:
    reports = []
    for path in paths:
        for degrade in (False, True) if include_degraded else (False,):
            try:
                reports.append(
                    benchmark_pdf(path, dpi=dpi, degrade=degrade, max_pages=max_pages)
                )
            except Exception as exc:  # a bad file must not kill the suite
                print(f"  skipped {Path(path).name} ({degrade=}): {exc}")
    return reports
