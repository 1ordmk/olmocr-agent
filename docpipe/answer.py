"""Retrieved chunks + a question -> a grounded answer from a local model.

Nothing leaves the machine: Ollama serves the model over localhost.

The one setting worth staring at is num_ctx. Ollama's default context window is
small -- 2048 in older builds, 4096 in newer -- and a prompt that exceeds it is
truncated from the front with no error and no warning. Retrieved context sits
at the front of the prompt, so the default silently discards the very thing the
answer depends on. It is set explicitly here for that reason.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Iterator

import requests

from . import config
from .index import Hit

SYSTEM = """You answer questions about a document the user has uploaded.

Rules:
- Use only the numbered excerpts provided. Do not use outside knowledge.
- Cite the page for every claim, like this: (p. 4).
- If the excerpts do not contain the answer, say "The excerpts provided don't
  cover that" and name what is missing. Do not guess.
- Some excerpts come from OCR and may contain recognition errors. If a passage
  looks garbled, say so rather than inventing a correction.
- Be concise and concrete."""


@dataclass
class Answer:
    text: str
    hits: list[Hit]
    pages: list[int]
    seconds: float
    model: str
    prompt_chars: int
    error: str | None = None
    timings: dict = field(default_factory=dict)


def ollama_models(url: str = config.OLLAMA_URL, timeout: float = 2.0) -> list[str]:
    """Models Ollama is serving, or [] if it is not running."""
    try:
        r = requests.get(f"{url}/api/tags", timeout=timeout)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for n, hit in enumerate(hits, 1):
        chunk = hit.chunk
        flag = ""
        if chunk.method == "ocr":
            conf = chunk.ocr_confidence
            flag = f", OCR, confidence {conf:.0f}" if conf is not None else ", OCR"
        blocks.append(f"[{n}] (p. {chunk.page_num}{flag})\n{chunk.text}")
    context = "\n\n".join(blocks)
    return (
        f"{SYSTEM}\n\n--- EXCERPTS ---\n{context}\n\n"
        f"--- QUESTION ---\n{question}\n\n--- ANSWER ---\n"
    )


def _options() -> dict:
    return {
        "num_ctx": config.NUM_CTX,
        "num_predict": config.NUM_PREDICT,
        "temperature": config.TEMPERATURE,
    }


def answer(
    question: str,
    hits: list[Hit],
    model: str = config.OLLAMA_MODEL,
    url: str = config.OLLAMA_URL,
    timeout: float = 180.0,
) -> Answer:
    prompt = build_prompt(question, hits)
    pages = sorted({h.chunk.page_num for h in hits})
    started = time.perf_counter()

    if not hits:
        return Answer(
            text="Nothing was retrieved for that question -- the index is empty.",
            hits=[], pages=[], seconds=0.0, model=model, prompt_chars=0,
            error="empty index",
        )

    try:
        r = requests.post(
            f"{url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "options": _options()},
            timeout=timeout,
        )
        r.raise_for_status()
        payload = r.json()
    except Exception as exc:
        return Answer(
            text="", hits=hits, pages=pages,
            seconds=time.perf_counter() - started,
            model=model, prompt_chars=len(prompt),
            error=f"{type(exc).__name__}: {exc}",
        )

    timings = {
        "load_ms": payload.get("load_duration", 0) / 1e6,
        "prompt_eval_tokens": payload.get("prompt_eval_count", 0),
        "eval_tokens": payload.get("eval_count", 0),
        "eval_ms": payload.get("eval_duration", 0) / 1e6,
    }
    if timings["eval_ms"]:
        timings["tokens_per_second"] = round(
            timings["eval_tokens"] / (timings["eval_ms"] / 1000), 1
        )
    return Answer(
        text=payload.get("response", "").strip(),
        hits=hits,
        pages=pages,
        seconds=round(time.perf_counter() - started, 2),
        model=model,
        prompt_chars=len(prompt),
        timings=timings,
    )


def answer_stream(
    question: str,
    hits: list[Hit],
    model: str = config.OLLAMA_MODEL,
    url: str = config.OLLAMA_URL,
    timeout: float = 180.0,
) -> Iterator[str]:
    """Token-by-token variant, for st.write_stream."""
    prompt = build_prompt(question, hits)
    try:
        with requests.post(
            f"{url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": True, "options": _options()},
            timeout=timeout,
            stream=True,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                piece = json.loads(line)
                if piece.get("response"):
                    yield piece["response"]
                if piece.get("done"):
                    break
    except Exception as exc:
        yield f"\n\n**Ollama error:** {type(exc).__name__}: {exc}"
