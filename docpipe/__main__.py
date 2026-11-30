"""Command line entry point, so the pipeline can be checked without the UI.

    python -m docpipe report.pdf
    python -m docpipe report.pdf --text
    python -m docpipe report.pdf --ask "what were the Q3 figures?"
    python -m docpipe report.pdf --benchmark
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import config
from .answer import answer, ollama_models
from .evaluate import benchmark_pdf
from .index import load_embedder
from .pipeline import cache_clear, process_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="docpipe", description=__doc__)
    p.add_argument("pdf", nargs="?", type=Path)
    p.add_argument("--ask", metavar="QUESTION", help="retrieve and answer")
    p.add_argument("--text", action="store_true", help="print the extracted text")
    p.add_argument("--benchmark", action="store_true", help="measure OCR accuracy")
    p.add_argument("--pages", type=int, default=None, help="max pages")
    p.add_argument("--dpi", type=int, default=config.OCR_DPI)
    p.add_argument("--top-k", type=int, default=config.TOP_K)
    p.add_argument("--model", default=config.OLLAMA_MODEL)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--fast-embed", action="store_true",
                   help="use the hashing fallback instead of the trained model")
    p.add_argument("--clear-cache", action="store_true")
    args = p.parse_args(argv)

    if args.clear_cache:
        print(f"removed {cache_clear()} cache entries")
        if args.pdf is None:
            return 0

    if args.pdf is None:
        p.print_help()
        return 1
    if not args.pdf.exists():
        print(f"no such file: {args.pdf}", file=sys.stderr)
        return 1

    if args.benchmark:
        for degrade in (False, True):
            report = benchmark_pdf(
                args.pdf, dpi=150, degrade=degrade, max_pages=args.pages or 3
            )
            print(
                f"{report.condition:>14}  CER {report.cer:6.2%}  "
                f"WER {report.wer:6.2%}  {report.seconds_per_page:.2f}s/page  "
                f"({len(report.pages)} pages at {report.dpi} DPI)"
            )
        print("\nSynthetic scans of a born-digital PDF: an optimistic bound.")
        return 0

    started = time.perf_counter()
    embedder = load_embedder(prefer_model=not args.fast_embed)
    processed = process_path(
        args.pdf,
        embedder=embedder,
        max_pages=args.pages,
        dpi=args.dpi,
        use_cache=not args.no_cache,
    )
    doc = processed.document

    print(f"{doc.filename}  ({doc.n_pages_total} pages in file)")
    print(f"  processed     {len(doc.pages)} pages in {time.perf_counter() - started:.1f}s"
          + ("  [cache]" if processed.from_cache else ""))
    print(f"  text layer    {len(doc.pages) - len(doc.ocr_pages)}")
    print(f"  OCR           {len(doc.ocr_pages)}")
    if doc.low_confidence_pages:
        print(f"  low confidence  pages {doc.low_confidence_pages}")
    print(f"  chunks        {len(processed.chunks)} "
          f"(target {config.CHUNK_TARGET_TOKENS} tokens)")
    print(f"  embedder      {embedder.name}")

    if args.text:
        print("\n" + "=" * 70)
        print(doc.text)

    if args.ask:
        if not ollama_models(timeout=2.0):
            print("\nOllama is not responding on localhost:11434 — run `ollama serve`.",
                  file=sys.stderr)
            return 2
        hits = processed.index.search(args.ask, k=args.top_k)
        print("\n" + "=" * 70)
        print(f"Q: {args.ask}\n")
        result = answer(args.ask, hits, model=args.model)
        if result.error:
            print(f"error: {result.error}", file=sys.stderr)
            return 2
        print(result.text)
        print(f"\n-- {result.model}, {result.seconds}s, "
              f"from pages {result.pages}")
        if result.timings.get("tokens_per_second"):
            print(f"-- {result.timings['prompt_eval_tokens']} prompt tokens, "
                  f"{result.timings['eval_tokens']} generated at "
                  f"{result.timings['tokens_per_second']} tok/s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
