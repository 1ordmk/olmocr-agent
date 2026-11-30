"""Streamlit front end for the document pipeline in `docpipe/`.

Everything shown here is produced by code in this repository running on this
machine: text comes from PyMuPDF or Tesseract, retrieval from a NumPy index,
answers from a local model served by Ollama. There are no sample outputs and
no simulated metrics.

olmOCR-7B, the vision-language model this repository is forked from, is a
separate path that needs a CUDA GPU; the sidebar says so rather than offering
it as though it were available.
"""

from __future__ import annotations

import time
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Document OCR & Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-header {
        text-align: center;
        padding: 1.6rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { margin-bottom: .2rem; }
    .main-header p  { margin: 0; opacity: .9; }
    .badge {
        display: inline-block; padding: .12rem .5rem; border-radius: 6px;
        font-size: .75rem; font-weight: 600; margin-right: .35rem;
    }
    .badge-text  { background: #d4edda; color: #155724; }
    .badge-ocr   { background: #d1ecf1; color: #0c5460; }
    .badge-low   { background: #fff3cd; color: #856404; }
    .badge-empty { background: #f8d7da; color: #721c24; }
    .excerpt {
        border-left: 3px solid #667eea; padding: .5rem .8rem; margin: .4rem 0;
        background: #f8f9fa; border-radius: 0 6px 6px 0; font-size: .9rem;
        white-space: pre-wrap;
    }
</style>
""",
    unsafe_allow_html=True,
)

try:
    from docpipe import answer as answer_mod
    from docpipe import config as cfg
    from docpipe import evaluate as eval_mod
    from docpipe import extract as extract_mod
    from docpipe import pipeline as pipe
    from docpipe.index import load_embedder

    IMPORT_ERROR = None
except Exception as exc:  # the app should explain itself, not traceback
    IMPORT_ERROR = exc


# --------------------------------------------------------------- resources


@st.cache_resource(show_spinner="Loading the embedding model…")
def get_embedder(prefer_model: bool):
    return load_embedder(prefer_model=prefer_model)


def badge(page) -> str:
    if page.method == "ocr":
        conf = page.ocr_confidence or 0.0
        if page.is_low_confidence:
            cls, label = "badge-low", f"OCR · low confidence {conf:.0f}"
        else:
            cls, label = "badge-ocr", f"OCR · confidence {conf:.0f}"
    elif page.method == "text-layer":
        cls, label = "badge-text", "text layer"
    else:
        cls, label = "badge-empty", "no text found"
    return f'<span class="badge {cls}">{label}</span>'


# ----------------------------------------------------------------- sidebar


def render_sidebar() -> dict:
    with st.sidebar:
        st.title("⚙️ Configuration")

        st.subheader("Extraction backend")
        st.radio(
            "Backend",
            ["Local — PyMuPDF + Tesseract"],
            index=0,
            label_visibility="collapsed",
        )
        st.caption(
            "**olmOCR-7B — unavailable on this machine.** The vendored pipeline "
            "(`olmocr/pipeline.py`) serves a 7B vision-language model through "
            "vLLM and needs a CUDA GPU with ≥24 GB of VRAM."
        )

        if not extract_mod.tesseract_available():
            st.error(
                "Tesseract not found — scanned pages cannot be read.\n\n"
                "`brew install tesseract`"
            )
        else:
            langs = [l for l in extract_mod.tesseract_languages() if l not in ("osd", "snum")]
            st.success(f"Tesseract ready · {', '.join(langs) or 'eng'}")
            if langs in ([], ["eng"]):
                st.caption("English only — `brew install tesseract-lang` adds the rest.")

        with st.expander("OCR settings"):
            dpi = st.slider("Raster DPI", 150, 400, cfg.OCR_DPI, step=50)
            st.caption("Accuracy drops off below ~200; above 300 costs time for little gain.")
            psm = st.selectbox(
                "Page segmentation",
                [
                    "6 — uniform block of text",
                    "3 — automatic",
                    "4 — single column",
                    "11 — sparse text",
                ],
                index=0,
            )
            workers = st.slider("Parallel OCR workers", 1, 12, cfg.MAX_WORKERS)
            max_pages = st.number_input("Max pages per document", 1, 2000, 50)

        with st.expander("Retrieval settings"):
            top_k = st.slider("Chunks retrieved (top-k)", 1, 12, cfg.TOP_K)
            st.caption(
                f"{top_k} × ~{cfg.CHUNK_TARGET_TOKENS} tokens ≈ "
                f"{top_k * cfg.CHUNK_TARGET_TOKENS:,} tokens of context "
                f"(num_ctx is {cfg.NUM_CTX:,})."
            )
            prefer_model = st.checkbox(
                "Use the trained embedding model",
                value=True,
                help=f"{cfg.EMBED_MODEL}. Unchecked falls back to a hashing "
                "embedder that needs no download and retrieves noticeably worse.",
            )
            use_cache = st.checkbox("Use the document cache", value=True)

        st.subheader("Answering")
        models = answer_mod.ollama_models()
        if models:
            default = models.index(cfg.OLLAMA_MODEL) if cfg.OLLAMA_MODEL in models else 0
            model = st.selectbox("Ollama model", models, index=default)
            st.caption(f"num_ctx {cfg.NUM_CTX:,} · temperature {cfg.TEMPERATURE}")
        else:
            model = cfg.OLLAMA_MODEL
            st.warning("Ollama is not responding on localhost:11434 — run `ollama serve`.")

        return {
            "dpi": dpi,
            "psm": psm.split(" ")[0],
            "workers": workers,
            "max_pages": int(max_pages),
            "top_k": top_k,
            "prefer_model": prefer_model,
            "use_cache": use_cache,
            "model": model,
            "ollama_up": bool(models),
        }


# ------------------------------------------------------------------- tabs


def tab_process(conf: dict) -> None:
    st.subheader("Process a document")
    uploads = st.file_uploader(
        "PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if not uploads:
        st.info(
            "Upload a PDF. Pages carrying a text layer are read directly; pages "
            "without one are rasterised and passed through Tesseract."
        )
        return

    if st.button("Process", type="primary"):
        embedder = get_embedder(conf["prefer_model"])
        bar = st.progress(0.0, text="starting")
        for upload in uploads:
            data = upload.getvalue()

            def on_progress(stage: str, frac: float, name=upload.name) -> None:
                bar.progress(frac, text=f"{name} — {stage}")

            started = time.perf_counter()
            processed = pipe.process(
                data,
                upload.name,
                embedder=embedder,
                max_pages=conf["max_pages"],
                dpi=conf["dpi"],
                tess_config=f"--oem 3 --psm {conf['psm']}",
                workers=conf["workers"],
                use_cache=conf["use_cache"],
                progress=on_progress,
            )
            st.session_state.setdefault("docs", {})[upload.name] = processed
            st.session_state["active_doc"] = upload.name
            st.success(
                f"**{upload.name}** — {len(processed.document.pages)} pages, "
                f"{len(processed.chunks)} chunks, "
                f"{time.perf_counter() - started:.1f}s"
                + (" (from cache)" if processed.from_cache else "")
            )
        bar.empty()

    docs = st.session_state.get("docs", {})
    if not docs:
        return

    st.divider()
    st.subheader("What came out")
    st.dataframe(
        pd.DataFrame([p.summary() for p in docs.values()]),
        width="stretch",
        hide_index=True,
    )

    processed = docs.get(st.session_state.get("active_doc"))
    if not processed:
        return

    pages = processed.document.pages
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pages", len(pages))
    c2.metric("From text layer", sum(1 for p in pages if p.method == "text-layer"))
    c3.metric("OCR'd", len(processed.document.ocr_pages))
    c4.metric("Chunks", len(processed.chunks))

    low = processed.document.low_confidence_pages
    if low:
        st.warning(
            f"Low OCR confidence on page(s) {', '.join(map(str, low))} — "
            "treat text from those pages as unreliable."
        )

    if processed.chunks:
        sizes = pd.DataFrame({"tokens": [c.n_tokens for c in processed.chunks]})
        fig = px.histogram(
            sizes,
            x="tokens",
            nbins=30,
            title=f"Chunk sizes — target {cfg.CHUNK_TARGET_TOKENS}, "
            f"ceiling {cfg.EMBED_MAX_TOKENS}",
        )
        fig.add_vline(x=cfg.CHUNK_TARGET_TOKENS, line_dash="dash")
        fig.add_vline(x=cfg.EMBED_MAX_TOKENS, line_dash="dot", line_color="crimson")
        st.plotly_chart(fig, width="stretch")


def tab_ask(conf: dict) -> None:
    docs = st.session_state.get("docs", {})
    if not docs:
        st.info("Process a document first.")
        return

    name = st.selectbox("Document", list(docs), key="ask_doc")
    processed = docs[name]

    question = st.text_input("Question", placeholder="What does this document say about …?")
    if not question:
        return

    hits = processed.index.search(question, k=conf["top_k"])
    if not hits:
        st.warning("Nothing was retrieved for that question.")
        return

    if not conf["ollama_up"]:
        st.error(
            "Ollama is not running, so there is no model to answer with. "
            "The retrieved excerpts are below."
        )
    else:
        st.markdown("#### Answer")
        box = st.empty()
        collected: list[str] = []
        started = time.perf_counter()
        for piece in answer_mod.answer_stream(question, hits, model=conf["model"]):
            collected.append(piece)
            box.markdown("".join(collected))
        pages = sorted({h.chunk.page_num for h in hits})
        st.caption(
            f"{conf['model']} · {time.perf_counter() - started:.1f}s · "
            f"drawn from page(s) {', '.join(map(str, pages))}"
        )

    st.markdown("#### Retrieved excerpts")
    st.caption(
        "Exactly what the model was given, in rank order. When an answer is "
        "wrong, the reason is usually visible here."
    )
    for n, hit in enumerate(hits, 1):
        chunk = hit.chunk
        flag = ""
        if chunk.method == "ocr" and chunk.ocr_confidence is not None:
            flag = f" · OCR conf {chunk.ocr_confidence:.0f}"
        with st.expander(
            f"[{n}] page {chunk.page_num} · {chunk.kind} · "
            f"{chunk.n_tokens} tokens · score {hit.score:.4f}{flag}"
        ):
            if hit.dense_rank is not None and hit.bm25_rank is not None:
                st.caption(
                    f"dense rank {hit.dense_rank + 1} · BM25 rank {hit.bm25_rank + 1}"
                )
            st.markdown(f'<div class="excerpt">{chunk.text}</div>', unsafe_allow_html=True)


def tab_viewer() -> None:
    docs = st.session_state.get("docs", {})
    if not docs:
        st.info("Process a document first.")
        return

    name = st.selectbox("Document", list(docs), key="view_doc")
    processed = docs[name]
    pages = processed.document.pages
    if not pages:
        st.warning("No pages were extracted from this file.")
        return

    numbers = [p.page_num for p in pages]
    page_num = st.select_slider("Page", options=numbers, value=numbers[0])
    page = next(p for p in pages if p.page_num == page_num)

    st.markdown(
        f"{badge(page)} <span style='color:#666'>{len(page.text):,} characters · "
        f"{page.seconds:.2f}s</span>",
        unsafe_allow_html=True,
    )

    if page.tables:
        st.markdown(f"**{len(page.tables)} table(s) detected on this page**")
        for table in page.tables:
            st.markdown(table)
        st.divider()

    st.text_area("Extracted text", page.text, height=420, label_visibility="collapsed")
    st.download_button(
        "Download all text",
        processed.document.text,
        file_name=f"{Path(name).stem}.txt",
    )


def tab_benchmark(conf: dict) -> None:
    st.subheader("OCR accuracy, measured")
    st.markdown(
        "Upload a **born-digital** PDF. Its text layer is correct by "
        "construction, so it can act as ground truth: the pages are rasterised "
        "into an image-only PDF, pushed back through the OCR tier, and the "
        "result is compared against the original text."
    )
    st.caption(
        "This measures recognition on a synthetic scan, which is an optimistic "
        "bound — real scans add skew, shadows and compression artefacts. The "
        "degraded condition adds blur, noise and a slight rotation to close "
        "part of that gap, but it is not a substitute for real scans."
    )

    upload = st.file_uploader("PDF with a text layer", type=["pdf"], key="bench")
    c1, c2, c3 = st.columns(3)
    dpi = c1.selectbox("Scan DPI", [100, 150, 200, 300], index=1)
    n_pages = c2.number_input("Pages to score", 1, 20, 3)
    degraded = c3.checkbox("Also run degraded", value=True)

    if upload and st.button("Run benchmark", type="primary"):
        tmp = Path(tempfile.gettempdir()) / upload.name
        tmp.write_bytes(upload.getvalue())
        reports = []
        with st.spinner("Rasterising and running OCR…"):
            for degrade in (False, True) if degraded else (False,):
                try:
                    reports.append(
                        eval_mod.benchmark_pdf(
                            tmp,
                            dpi=dpi,
                            degrade=degrade,
                            max_pages=int(n_pages),
                            workers=conf["workers"],
                        )
                    )
                except Exception as exc:
                    st.error(f"{type(exc).__name__}: {exc}")
        st.session_state["bench_reports"] = reports

    reports = st.session_state.get("bench_reports", [])
    if not reports:
        return

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "condition": r.condition,
                    "DPI": r.dpi,
                    "pages": len(r.pages),
                    "CER": f"{r.cer:.2%}",
                    "WER": f"{r.wer:.2%}",
                    "s/page": r.seconds_per_page,
                }
                for r in reports
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    for r in reports:
        with st.expander(f"Per page — {r.condition}"):
            st.dataframe(
                pd.DataFrame([vars(p) for p in r.pages]),
                width="stretch",
                hide_index=True,
            )


def tab_pipeline() -> None:
    st.subheader("Settings in effect")
    st.caption("Read from `docpipe/config.py` — the values the code actually uses.")

    st.dataframe(
        pd.DataFrame(
            [
                (
                    "Text-layer threshold",
                    f"{cfg.TEXT_LAYER_MIN_CHARS} characters",
                    "Below this, a page is treated as scanned",
                ),
                ("OCR raster", f"{cfg.OCR_DPI} DPI", "Tesseract degrades below ~200 DPI"),
                ("Tesseract", cfg.TESSERACT_CONFIG, "LSTM engine, uniform text block"),
                ("Embedding model", cfg.EMBED_MODEL, f"{cfg.EMBED_DIM} dimensions"),
                (
                    "Encoder window",
                    f"{cfg.EMBED_MAX_TOKENS} tokens",
                    "Hard ceiling — the model truncates past it, silently",
                ),
                ("Chunk target", f"{cfg.CHUNK_TARGET_TOKENS} tokens", "≈1,600 characters"),
                ("Chunk overlap", f"{cfg.CHUNK_OVERLAP_TOKENS} tokens", "20%"),
                (
                    "Retrieved",
                    f"top {cfg.TOP_K}",
                    f"≈{cfg.TOP_K * cfg.CHUNK_TARGET_TOKENS:,} tokens of context",
                ),
                (
                    "Retrieval",
                    "dense + BM25 (RRF)" if cfg.USE_HYBRID else "dense only",
                    "BM25 catches exact names and figures",
                ),
                (
                    "num_ctx",
                    f"{cfg.NUM_CTX:,}",
                    "Set explicitly; Ollama's default truncates the prompt silently",
                ),
            ],
            columns=["Setting", "Value", "Why"],
        ),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("Cache")
    st.caption(f"`{cfg.CACHE_DIR}` — keyed by the sha256 of the file bytes.")
    entries = pipe.cache_entries()
    if entries:
        st.dataframe(
            pd.DataFrame(entries)[["doc_id", "filename", "embedder", "size_mb"]],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Cache is empty.")
    if st.button("Clear cache"):
        st.success(f"Removed {pipe.cache_clear()} entries.")


# -------------------------------------------------------------------- main


def main() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1>📄 Document OCR &amp; Q&amp;A</h1>
            <p>PyMuPDF + Tesseract extraction · local retrieval · answers with page citations</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if IMPORT_ERROR is not None:
        st.error(f"The pipeline could not be imported: `{IMPORT_ERROR}`")
        st.code(
            "python3 -m venv .venv\n"
            ".venv/bin/pip install -r requirements.txt\n"
            ".venv/bin/streamlit run olmocr_app.py",
            language="bash",
        )
        return

    conf = render_sidebar()
    tabs = st.tabs(["📁 Process", "💬 Ask", "📖 Pages", "🏆 Benchmark", "⚙️ Pipeline"])
    with tabs[0]:
        tab_process(conf)
    with tabs[1]:
        tab_ask(conf)
    with tabs[2]:
        tab_viewer()
    with tabs[3]:
        tab_benchmark(conf)
    with tabs[4]:
        tab_pipeline()


if __name__ == "__main__":
    main()
