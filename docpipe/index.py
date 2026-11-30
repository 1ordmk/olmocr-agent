"""Chunks -> vectors -> retrieval.

Cosine similarity over a plain NumPy matrix. A 300-page PDF is roughly 800
chunks; 800 x 384 float32 is about 1.2 MB and a full scan is a single matrix
multiply, well under a millisecond. A vector database earns its keep somewhere
past ~50k chunks, which no single document reaches.

Dense retrieval is blended with BM25 by reciprocal rank fusion, because exact
tokens -- names, figures, section numbers -- are what embeddings smooth over
and what people actually search for.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from . import config
from .chunk import Chunk, approx_tokens


class Embedder(Protocol):
    name: str
    max_tokens: int

    def encode(self, texts: list[str]) -> np.ndarray: ...
    def count_tokens(self, text: str) -> int: ...


class SentenceTransformerEmbedder:
    """bge-small-en-v1.5: 384 dimensions, 512-token window, ~130 MB on disk.

    Chosen over all-MiniLM-L6-v2, whose window is only 256 tokens and would
    force chunks small enough to break up ordinary paragraphs.
    """

    def __init__(self, model_name: str = config.EMBED_MODEL):
        import transformers
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self.max_tokens = min(
            int(getattr(self.model, "max_seq_length", config.EMBED_MAX_TOKENS)),
            config.EMBED_MAX_TOKENS,
        )
        # count_tokens() is asked to measure whole paragraphs, which are often
        # longer than the window -- that is how the chunker learns to split
        # them. The tokenizer logs "sequence length is longer than the maximum"
        # on each such call, which reads exactly like the silent-truncation bug
        # this design exists to avoid. Quietened here so the real thing would
        # stand out; the invariant itself is held by the ceiling in Chunker and
        # checked by test_no_chunk_exceeds_the_encoder_ceiling.
        transformers.logging.set_verbosity_error()

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        # bge models are trained with an instruction prefix on the query side.
        prefix = "Represent this sentence for searching relevant passages: "
        return self.encode([prefix + text])[0]


class HashingEmbedder:
    """Dependency-free fallback so the app still answers if torch is absent.

    A hashed bag of character n-grams. Markedly worse than a trained encoder;
    it exists so that a missing model degrades retrieval instead of breaking
    the application.
    """

    def __init__(self, dim: int = 512):
        self.name = "hashing-ngram (fallback)"
        self.dim = dim
        self.max_tokens = config.EMBED_MAX_TOKENS

    def count_tokens(self, text: str) -> int:
        return approx_tokens(text)

    @staticmethod
    def _bucket(gram: str) -> int:
        # zlib.crc32, not hash(): Python salts string hashing per process, so
        # hash() would put the same n-gram in a different bucket on every run
        # and a cached index would never match a fresh query.
        return zlib.crc32(gram.encode("utf-8"))

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = f" {text.lower()} "
        for n in (3, 4, 5):
            for i in range(len(t) - n + 1):
                v[self._bucket(t[i : i + n]) % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def load_embedder(prefer_model: bool = True) -> Embedder:
    if prefer_model:
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            pass
    return HashingEmbedder()


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self._bm25 = None
        if config.USE_HYBRID:
            try:
                from rank_bm25 import BM25Okapi

                self._bm25 = BM25Okapi([self._tokenize(c.text) for c in chunks])
            except Exception:
                self._bm25 = None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        import re

        return re.findall(r"[a-z0-9_./-]+", text.lower())

    # ------------------------------------------------------------- retrieval

    def search(self, query: str, k: int = config.TOP_K) -> list[Hit]:
        if not self.chunks:
            return []
        qv = (
            self.embedder.encode_query(query)
            if hasattr(self.embedder, "encode_query")
            else self.embedder.encode([query])[0]
        )
        dense_scores = self.vectors @ qv
        dense_order = np.argsort(-dense_scores)

        if self._bm25 is None:
            top = dense_order[:k]
            return [
                Hit(self.chunks[i], float(dense_scores[i]), dense_rank=r)
                for r, i in enumerate(top)
            ]

        bm25_scores = self._bm25.get_scores(self._tokenize(query))
        bm25_order = np.argsort(-bm25_scores)

        dense_rank = {int(idx): r for r, idx in enumerate(dense_order)}
        bm25_rank = {int(idx): r for r, idx in enumerate(bm25_order)}

        fused: dict[int, float] = {}
        pool = set(map(int, dense_order[: k * 4])) | set(map(int, bm25_order[: k * 4]))
        for i in pool:
            score = 1.0 / (config.RRF_K + dense_rank[i] + 1)
            score += 1.0 / (config.RRF_K + bm25_rank[i] + 1)
            fused[i] = score

        ranked = sorted(fused, key=lambda i: -fused[i])[:k]
        return [
            Hit(self.chunks[i], fused[i], dense_rank[i], bm25_rank[i]) for i in ranked
        ]

    # ------------------------------------------------------------ persistence

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "vectors.npz", vectors=self.vectors)
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False)
        )

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> "Index":
        vectors = np.load(directory / "vectors.npz")["vectors"]
        chunks = [Chunk.from_dict(d) for d in json.loads((directory / "chunks.json").read_text())]
        return cls(chunks, vectors, embedder)


def build_index(chunks: list[Chunk], embedder: Embedder, batch_size: int = 32) -> Index:
    texts = [c.text for c in chunks]
    vectors = (
        embedder.encode(texts, batch_size=batch_size)
        if "batch_size" in embedder.encode.__code__.co_varnames
        else embedder.encode(texts)
    )
    return Index(chunks, vectors, embedder)
