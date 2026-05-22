"""
Streamlit UI for Video RAG.

One-command start:
    streamlit run app.py

Requires Ollama running locally:
    ollama serve
    ollama pull llava:7b
    ollama pull nomic-embed-text
"""

import os
import tempfile
from pathlib import Path

import streamlit as st

os.environ["CHROMA_TELEMETRY"] = "false"
import chromadb
import ollama as _ollama

from src import config
from src.ingest import ingest, is_video_indexed
from src.query import query
from src.utils import extract_video_id


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Video RAG",
    page_icon="🎬",
    layout="wide",
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _yt_link(video_url: str, timestamp_seconds: float) -> str:
    """Build a YouTube URL that jumps to a specific timestamp."""
    t = int(timestamp_seconds)
    sep = "&" if "?" in video_url else "?"
    return f"{video_url}{sep}t={t}s"


def _check_ollama() -> tuple[bool, str]:
    """Return (ok, status_message) for the Ollama connection and required models."""
    try:
        models = _ollama.list()
        names = [m.model for m in models.models]
        missing = [m for m in [config.VISION_MODEL, config.EMBED_MODEL]
                   if not any(m in n for n in names)]
        if missing:
            return False, f"Missing models: {', '.join(missing)}"
        return True, "Ready"
    except Exception:
        return False, "Cannot reach Ollama — run: ollama serve"


def _show_sources(sources: list) -> None:
    """Render frame thumbnails and transcript chunks inside an expander."""
    frame_srcs = [s for s in sources if s["record_type"] == "frame"]
    trans_srcs = [s for s in sources if s["record_type"] == "transcript"]

    if not frame_srcs and not trans_srcs:
        return

    with st.expander("Sources", expanded=False):
        if frame_srcs:
            st.markdown("**Frames**")
            cols = st.columns(min(len(frame_srcs), 4))
            for col, src in zip(cols, frame_srcs):
                with col:
                    p = Path(src["frame_path"])
                    if src["frame_path"] and p.exists():
                        st.image(str(p), use_container_width=True)
                    link = _yt_link(src["video_url"], src["timestamp"])
                    st.caption(
                        f"[{src['timestamp_str']}]({link})"
                        f"  ·  score {src['similarity_score']:.2f}"
                    )

        if trans_srcs:
            st.markdown("**Transcript**")
            for src in trans_srcs:
                link = _yt_link(src["video_url"], src["timestamp"])
                st.markdown(
                    f"[▶ {src['timestamp_str']}]({link})"
                    f"  ·  score {src['similarity_score']:.2f}"
                )
                st.markdown(f"> {src['description']}")


# ── Session state ─────────────────────────────────────────────────────────────

def _init_session() -> None:
    if "collection" not in st.session_state:
        client = chromadb.EphemeralClient()
        st.session_state.collection = client.get_or_create_collection(
            name="video_frames",
            metadata={"hnsw:space": "cosine"},
        )
    if "work_dir" not in st.session_state:
        st.session_state.work_dir = Path(tempfile.mkdtemp())
    if "ingested_url" not in st.session_state:
        st.session_state.ingested_url = None
    if "frame_count" not in st.session_state:
        st.session_state.frame_count = 0
    if "transcript_count" not in st.session_state:
        st.session_state.transcript_count = 0
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def _clear_session() -> None:
    for key in ["collection", "work_dir", "ingested_url",
                "frame_count", "transcript_count", "chat_history"]:
        st.session_state.pop(key, None)
    _init_session()


_init_session()
ollama_ok, ollama_msg = _check_ollama()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🎬 Video RAG")
    st.caption("Locally powered by Ollama · ChromaDB · yt-dlp")
    st.divider()

    if ollama_ok:
        st.success("Ollama ✓  Ready")
    else:
        st.error("Ollama offline")
        st.caption(ollama_msg)
        st.code(
            "ollama serve\n"
            f"ollama pull {config.VISION_MODEL}\n"
            f"ollama pull {config.EMBED_MODEL}",
            language="bash",
        )

    st.divider()

    top_k = st.slider(
        "Sources per answer (K)",
        min_value=2,
        max_value=10,
        value=config.TOP_K_RESULTS,
        help="Number of frames + transcript chunks retrieved per question.",
    )

    st.divider()

    if st.button("🗑 Clear session", use_container_width=True):
        _clear_session()
        st.rerun()

    if st.session_state.ingested_url:
        st.divider()
        st.markdown("**Indexed**")
        st.caption(st.session_state.ingested_url)
        st.markdown(
            f"· {st.session_state.frame_count} frames  \n"
            f"· {st.session_state.transcript_count} transcript chunks"
        )


# ── Main — header ─────────────────────────────────────────────────────────────

st.title("Video RAG")
st.caption(
    "Index any YouTube video and ask questions about what was shown and said. "
    "Answers are grounded in real frames and captions — not hallucinated."
)
st.divider()


# ── Ingest ────────────────────────────────────────────────────────────────────

url_col, btn_col = st.columns([5, 1])
with url_col:
    url_input = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed",
    )
with btn_col:
    analyze_clicked = st.button(
        "Analyze",
        type="primary",
        disabled=not url_input or not ollama_ok,
        use_container_width=True,
    )

if analyze_clicked and url_input:
    try:
        video_id = extract_video_id(url_input)
    except ValueError as exc:
        st.error(f"Invalid YouTube URL: {exc}")
    else:
        if st.session_state.ingested_url and st.session_state.ingested_url != url_input:
            st.warning(
                "A video is already indexed. "
                "Click **Clear session** in the sidebar to analyze a different video."
            )
        elif is_video_indexed(st.session_state.collection, video_id):
            st.info("This video is already indexed — ask questions below.")
        else:
            with st.status("Analyzing video...", expanded=True) as status:
                st.write("Downloading video and extracting frames...")
                bar = st.progress(0.0)
                step = st.empty()

                def _on_progress(current: int, total: int, label: str) -> None:
                    bar.progress(current / total)
                    step.write(f"Describing frame {current}/{total}  [{label}]")

                try:
                    frames = ingest(
                        url_input,
                        st.session_state.work_dir,
                        st.session_state.collection,
                        progress_callback=_on_progress,
                    )
                    all_meta = st.session_state.collection.get(include=["metadatas"])
                    n_trans = sum(
                        1 for m in all_meta["metadatas"]
                        if m.get("record_type") == "transcript"
                    )
                    st.session_state.ingested_url = url_input
                    st.session_state.frame_count = len(frames)
                    st.session_state.transcript_count = n_trans
                    st.session_state.chat_history = []
                    bar.progress(1.0)
                    step.write(
                        f"✓ {len(frames)} frames · {n_trans} transcript chunks indexed"
                    )
                    status.update(label="Ready to answer questions!", state="complete")
                except Exception as exc:
                    status.update(label="Ingestion failed.", state="error")
                    st.error(str(exc))

if st.session_state.ingested_url:
    st.success(
        f"**{st.session_state.frame_count} frames · "
        f"{st.session_state.transcript_count} transcript chunks** indexed. "
        "Clear session in the sidebar to analyze a different video."
    )

st.divider()


# ── Q&A ───────────────────────────────────────────────────────────────────────

if not st.session_state.ingested_url:
    st.info("Analyze a YouTube video above to unlock Q&A.")
    st.stop()

# Render chat history
for entry in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        st.markdown(entry["answer"])
        _show_sources(entry["sources"])

# New question input
if prompt := st.chat_input("Ask a question about the video..."):
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = query(st.session_state.collection, prompt, k=top_k)
                st.markdown(result["answer"])
                _show_sources(result["sources"])
                st.session_state.chat_history.append({
                    "question": prompt,
                    "answer": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as exc:
                st.error(f"Query failed: {exc}")
