# Document OCR & Q&A

Upload a PDF, get the text out with page numbers attached, ask questions about
it, and get answers that cite the page they came from. Everything runs locally
on CPU — no GPU, no API keys, nothing leaves the machine.

```bash
brew install tesseract        # the OCR engine itself
./run_app.sh                  # creates .venv on first run, then starts the UI
```

Then open http://localhost:8501.

For answering you also need [Ollama](https://ollama.com) running with a model
pulled:

```bash
ollama pull llama3.1:8b
```

Extraction, chunking and retrieval work without Ollama; only the answer step
needs it.

---

## What this repository is

It is a fork of [`allenai/olmocr`](https://github.com/allenai/olmocr)
(Apache-2.0). Everything under `olmocr/`, `scripts/`, `docs/` and most of
`tests/` is AllenAI's work, unchanged.

What was added here:

| Path | What it is |
|---|---|
| `docpipe/` | The local pipeline: extraction, chunking, indexing, answering |
| `olmocr_app.py` | The Streamlit UI over that pipeline |
| `tests/test_docpipe.py` | Tests for the above |

**olmOCR-7B is not what runs here.** The vendored pipeline
(`olmocr/pipeline.py`) serves a 7B vision-language model through vLLM and needs
a CUDA GPU with roughly 24 GB of VRAM; `pyproject.toml` pins `vllm` and the
Dockerfile is a CUDA image. There is no Apple-silicon path. `docpipe/` is the
pipeline that works without one, and the UI says so rather than offering a
model dropdown that cannot deliver.

When a GPU is available, upstream's pipeline is the better extractor for
multi-column layouts, handwriting and equations. On a laptop, a text layer plus
Tesseract is what there is.

---

## The pipeline

```
PDF bytes
  │
  ├─ sha256 ────────────────── cache hit? → load index, done
  │
  ├─ per page:
  │     find_tables()          → markdown, kept atomic
  │     get_text("blocks")     → prose, minus blocks inside a table
  │     < 100 chars?           → rasterise at 300 DPI → Tesseract
  │                              (ThreadPoolExecutor, 8 workers)
  │
  ├─ chunk  400 tokens target, 80 overlap, 512 ceiling
  │         boundaries: page → paragraph → sentence
  │
  ├─ embed  bge-small-en-v1.5 → (n, 384) float32, normalised
  │
  └─ ask    top-5 by RRF(dense, BM25) → Ollama → answer + page citations
```

### The numbers, and why they are those numbers

Every value lives in [`docpipe/config.py`](docpipe/config.py).

| Setting | Value | Why |
|---|---|---|
| Text-layer threshold | 100 characters | Below it, a page is treated as scanned. Running OCR over a born-digital page makes the output *worse* |
| OCR raster | 300 DPI | Tesseract degrades sharply below ~200 DPI on 10pt text; 400+ triples the time for little gain |
| Tesseract | `--oem 3 --psm 6` | LSTM engine, uniform block of text. `--psm 3` for mixed layouts, selectable in the UI |
| **Encoder window** | **512 tokens** | `bge-small-en-v1.5`'s limit. Past it the model truncates *silently* — you embed half a chunk and believe you indexed all of it |
| Chunk target | 400 tokens (~1,600 chars) | Under the ceiling with room for the overlap |
| Chunk overlap | 80 tokens (20%) | A sentence crossing a boundary still appears whole somewhere |
| Minimum chunk | 50 tokens | Merged forward, so a stray heading is not its own index entry |
| Retrieved | top 5 | 5 × 400 = 2,000 tokens of context |
| `num_ctx` | 8,192 | Set explicitly. Ollama's default is small (2048/4096) and truncates the prompt **from the front**, silently dropping retrieved context |

The ceiling is the constraint everything else follows from: pick the embedding
model first, then size chunks to its window. `all-MiniLM-L6-v2` was the
alternative, and its window is only 256 tokens — small enough to break up
ordinary paragraphs.

### Why no vector database

A 300-page PDF is roughly 800 chunks, and 800 × 384 float32 is about 1.2 MB.
Scanning all of it is one matrix multiply. Measured on this machine:

| | time |
|---|---|
| Encode the query | 5.53 ms |
| Dense scan, 51 chunks | 0.001 ms |
| Dense scan, 50,000 chunks (77 MB) | 0.397 ms |
| BM25 scoring | 0.03 ms |
| **Full hybrid search** | **5.57 ms** |

The search is not the cost — encoding the query is, by a factor of fourteen
even against a corpus a thousand times larger than this one. An index that made
the scan faster would be optimising 7% of the query. Retrieval blends the dense
score with BM25 through reciprocal rank fusion, because exact tokens (names,
figures, section numbers) are what embeddings smooth over.

### What is recorded per page

Which tier produced the text, and for OCR'd pages the mean Tesseract word
confidence. Pages below 70 are flagged in the UI and marked in the prompt, so
the model is told when a passage may be misrecognised rather than being left to
invent a correction.

---

## Measured, not estimated

On an M4 Pro (14 cores, 24 GB, no GPU), against a 21-page born-digital PDF and
a 5-page synthetic scan of it:

| Stage | Measured |
|---|---|
| Text-layer extraction | 21 pages in 1.51 s — **14 pages/s** |
| OCR at 300 DPI, 1 thread | **2.46 s/page** |
| OCR at 300 DPI, 8 threads | **0.65 s/page** — 3.8× speed-up |
| Chunking | 51 chunks in 0.04 s |
| Embedding | 51 chunks in 0.54 s — **94 chunks/s** |
| Retrieval | 5.57 ms per query |
| Embedder load (once per process) | 5.13 s |
| Answer, llama3.1:8b | 1,800-token prompt, **47 tok/s** |

OCR accuracy on a synthetic scan at 150 DPI, 4 pages, against the original
text layer:

| Condition | CER | WER |
|---|---|---|
| Clean scan | 6.93% | 12.24% |
| Degraded (blur, noise, rotation) | 8.24% | 14.83% |

Pages that are mostly prose score far better than the average — the first page
of that document comes in at **3.6% CER**. Code blocks, tables and dense
typography are what pull the figure up. Reproduce any of this with
`--benchmark`; do not quote these numbers for your own hardware or documents.

Threads rather than processes, because `pytesseract` shells out to the
`tesseract` binary and releases the GIL for the whole of the expensive part.
A process pool was the first implementation and was wrong: macOS spawns rather
than forks, so each worker re-imports `__main__`, which raises
`BrokenProcessPool` under Streamlit and kills OCR for the whole document.

---

## Using it from the command line

```bash
.venv/bin/python -m docpipe report.pdf
.venv/bin/python -m docpipe report.pdf --text
.venv/bin/python -m docpipe report.pdf --ask "what were the Q3 figures?"
.venv/bin/python -m docpipe report.pdf --benchmark
```

---

## Measuring OCR accuracy

The Benchmark tab, and `--benchmark`, measure the OCR tier against ground
truth. The trick is that ground truth is free for a born-digital PDF: its text
layer is correct by construction. The pages are rasterised into an image-only
PDF, pushed back through the OCR tier, and compared against the original with
CER and WER.

**This is an optimistic bound.** It measures recognition on a clean synthetic
scan. A real scan adds skew, shadows, bleed-through and compression artefacts.
The degraded condition (blur, noise, slight rotation) closes part of that gap
and is reported alongside the clean one, but a number that represents real
scanned documents still requires real scanned documents.

---

## What it does not do

- **Handwriting.** Tesseract is poor at it. This is squarely what olmOCR-7B is for.
- **Complex multi-column reading order.** `--psm 6` will interleave two columns
  into nonsense. Getting this right is the vision model's main advantage.
- **Equations to LaTeX.** Not attempted.
- **Charts and figures.** Not attempted.
- **Languages other than English**, unless more tessdata is installed:
  `brew install tesseract-lang`. The UI reports which languages are present.

---

## Tests

```bash
.venv/bin/python -m pytest tests/test_docpipe.py -v
```

They build PDFs in memory, read them back through both tiers, and check the
invariants that matter: no chunk exceeds the encoder window, chunks overlap,
tables stay intact and keep their header, page numbers survive to the chunk,
and retrieval finds the page holding a distinctive phrase.

---

## License and attribution

Apache-2.0, inherited from
[`allenai/olmocr`](https://github.com/allenai/olmocr). The `LICENSE` file is
theirs and applies to the vendored tree. Upstream's history was squashed into
a single commit when this fork was created, so `git log` does not show their
authorship — it is recorded here instead.

olmOCR is research by the Allen Institute for AI; the benchmark figures
published in their repository are theirs and are not reproduced or claimed
here.
