"""Pages -> chunks sized to the embedding model's context window.

The ceiling is the constraint everything else follows from: the encoder
silently truncates anything past its window, so a chunk that exceeds it is
indexed only in part while appearing complete. The target leaves room for the
overlap to be added without crossing that line.

Boundaries are chosen in order of preference -- page, paragraph, sentence --
and a table is never split except by rows, with its header repeated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Callable, Iterable

from . import config
from .extract import Document, Page

_PARAGRAPH = re.compile(r"[^\n]+(?:\n(?!\s*\n)[^\n]*)*")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def approx_tokens(text: str) -> int:
    """Cheap token estimate: English prose runs about four characters a token.

    Only a stand-in. build_index() rebuilds with the encoder's own tokenizer so
    the ceiling is enforced against the real count, not this approximation.
    """
    return max(1, round(len(text) / 4))


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    page_num: int
    text: str
    char_start: int          # offset within the page's text
    char_end: int
    method: str              # inherited from the page: text-layer | ocr
    ocr_confidence: float | None
    kind: str                # "prose" | "table"
    n_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)

    @property
    def citation(self) -> str:
        return f"p. {self.page_num}"


def _spans(pattern: re.Pattern, text: str, base: int = 0) -> list[tuple[str, int, int]]:
    return [
        (m.group(0), base + m.start(), base + m.end())
        for m in pattern.finditer(text)
        if m.group(0).strip()
    ]


def _sentence_spans(text: str, base: int) -> list[tuple[str, int, int]]:
    out, pos = [], 0
    for part in _SENTENCE_END.split(text):
        if not part:
            continue
        start = text.find(part, pos)
        if start < 0:
            start = pos
        end = start + len(part)
        pos = end
        if part.strip():
            out.append((part, base + start, base + end))
    return out or [(text, base, base + len(text))]


def _split_table(md: str, budget: int, count: Callable[[str], int]) -> list[str]:
    """Split an oversized markdown table by rows, repeating the header.

    Without the repeated header the second half is a grid of numbers with no
    column names, which is worse than useless to a retrieval model.
    """
    if count(md) <= budget:
        return [md]
    lines = md.split("\n")
    if len(lines) < 3:
        return [md]
    header, rule, body = lines[0], lines[1], lines[2:]
    out, current = [], []
    for row in body:
        trial = "\n".join([header, rule, *current, row])
        if current and count(trial) > budget:
            out.append("\n".join([header, rule, *current]))
            current = [row]
        else:
            current.append(row)
    if current:
        out.append("\n".join([header, rule, *current]))
    return out


class Chunker:
    def __init__(
        self,
        count_tokens: Callable[[str], int] = approx_tokens,
        target: int = config.CHUNK_TARGET_TOKENS,
        overlap: int = config.CHUNK_OVERLAP_TOKENS,
        minimum: int = config.CHUNK_MIN_TOKENS,
        ceiling: int = config.EMBED_MAX_TOKENS,
    ):
        self.count = count_tokens
        self.target = target
        self.overlap = overlap
        self.minimum = minimum
        self.ceiling = ceiling

    # ---------------------------------------------------------------- units

    def _units(self, page: Page) -> list[tuple[str, int, int]]:
        """Paragraphs, falling back to sentences for paragraphs over target."""
        units: list[tuple[str, int, int]] = []
        for para, start, end in _spans(_PARAGRAPH, page.text):
            if self.count(para) <= self.target:
                units.append((para, start, end))
            else:
                units.extend(_sentence_spans(para, start))
        return units

    def _overlap_tail(self, units: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
        """The trailing sentences of a chunk, up to the overlap budget."""
        tail, total = [], 0
        for unit in reversed(units):
            n = self.count(unit[0])
            if total + n > self.overlap:
                break
            tail.insert(0, unit)
            total += n
        return tail

    # --------------------------------------------------------------- public

    def chunk_page(self, page: Page, doc_id: str, start_id: int) -> list[Chunk]:
        chunks: list[Chunk] = []
        next_id = start_id

        def emit(units: list[tuple[str, int, int]], kind: str) -> None:
            nonlocal next_id
            text = ("\n".join(u[0] for u in units)).strip()
            if not text:
                return
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=next_id,
                    page_num=page.page_num,
                    text=text,
                    char_start=units[0][1],
                    char_end=units[-1][2],
                    method=page.method,
                    ocr_confidence=page.ocr_confidence,
                    kind=kind,
                    n_tokens=self.count(text),
                )
            )
            next_id += 1

        # Tables first, each atomic.
        for table in page.tables:
            for part in _split_table(table, self.ceiling, self.count):
                emit([(part, 0, len(part))], "table")

        current: list[tuple[str, int, int]] = []
        current_tokens = 0
        for unit, start, end in self._units(page):
            n = self.count(unit)
            if current and current_tokens + n > self.target:
                emit(current, "prose")
                current = self._overlap_tail(current)
                current_tokens = sum(self.count(u[0]) for u in current)
            current.append((unit, start, end))
            current_tokens += n
        if current:
            emit(current, "prose")

        return self._merge_small(chunks)

    def _merge_small(self, chunks: list[Chunk]) -> list[Chunk]:
        """Fold undersized prose chunks into the next one on the same page."""
        out: list[Chunk] = []
        for chunk in chunks:
            if (
                out
                and chunk.kind == "prose"
                and out[-1].kind == "prose"
                and out[-1].n_tokens < self.minimum
                and out[-1].n_tokens + chunk.n_tokens <= self.ceiling
            ):
                prev = out.pop()
                merged_text = f"{prev.text}\n{chunk.text}"
                chunk = Chunk(
                    doc_id=prev.doc_id,
                    chunk_id=prev.chunk_id,
                    page_num=prev.page_num,
                    text=merged_text,
                    char_start=prev.char_start,
                    char_end=chunk.char_end,
                    method=prev.method,
                    ocr_confidence=prev.ocr_confidence,
                    kind="prose",
                    n_tokens=self.count(merged_text),
                )
            out.append(chunk)
        return out

    def chunk_document_pages(self, pages: Iterable[Page], doc_id: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            chunks.extend(self.chunk_page(page, doc_id, len(chunks)))
        return self.enforce_ceiling(chunks)

    def chunk_document(self, doc: Document) -> list[Chunk]:
        return self.chunk_document_pages(doc.pages, doc.doc_id)

    def enforce_ceiling(self, chunks: list[Chunk]) -> list[Chunk]:
        """Last line of defence: hard-split anything still over the ceiling.

        Reached when a single sentence is longer than the encoder window, which
        happens with OCR'd pages that lost their punctuation.
        """
        out: list[Chunk] = []
        for chunk in chunks:
            if chunk.n_tokens <= self.ceiling:
                out.append(chunk)
                continue
            words = chunk.text.split(" ")
            step = max(1, len(words) * self.target // max(chunk.n_tokens, 1))
            for i in range(0, len(words), step):
                piece = " ".join(words[i : i + step])
                out.append(
                    Chunk(
                        doc_id=chunk.doc_id,
                        chunk_id=len(out),
                        page_num=chunk.page_num,
                        text=piece,
                        char_start=chunk.char_start,
                        char_end=chunk.char_end,
                        method=chunk.method,
                        ocr_confidence=chunk.ocr_confidence,
                        kind=chunk.kind,
                        n_tokens=self.count(piece),
                    )
                )
        for i, chunk in enumerate(out):
            chunk.chunk_id = i
        return out
