"""
Query pipeline: user question → grounded visual answer.

Pipeline stages (run on every question):
    1. embed_question()      — embed the question with nomic-embed-text
    2. search_frames()       — ChromaDB semantic search → top-K records by similarity
                               (may include both frame descriptions and transcript chunks)
                               then re-sorted by timestamp (chronological order)
    3. load_frame_images()   — load JPEG bytes for frame records only
    4. answer_question()     — build a prompt with transcript text + frame images,
                               send to llava:7b → grounded answer
    5. query()               — orchestrator: splits results by record_type,
                               routes frames to visual and transcripts to text context

Design principles:
    - Both record types (frame, transcript) live in one collection and are
      retrieved together. The query() orchestrator separates them before
      building the prompt, so the VLM sees transcript text as context AND
      actual frame images — combining audio and visual grounding.
    - search_frames re-sorts by timestamp AFTER similarity ranking so the
      model receives content in chronological order — better temporal reasoning.
    - load_frame_images silently skips missing files (Streamlit Cloud resets).
    - similarity_score = 1 - distance, so 1.0 means perfect match.
"""

import os
from pathlib import Path
from typing import TypedDict

import ollama

from src import config

os.environ["CHROMA_TELEMETRY"] = "false"
import chromadb  # noqa: E402


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class FrameResult(TypedDict):
    """A single record returned by semantic search — frame or transcript chunk.

    record_type distinguishes the two:
        "frame"      — has a JPEG on disk at frame_path; description is llava's text
        "transcript" — frame_path is ""; description is the caption text
    """
    frame_id: str
    record_type: str       # "frame" | "transcript"
    video_id: str
    video_url: str
    sequence_number: int
    frame_index: int
    timestamp: float
    timestamp_str: str
    frame_path: str
    description: str
    similarity_score: float


class QueryResult(TypedDict):
    """Everything returned by a single query() call."""
    answer: str
    sources: list[FrameResult]  # all retrieved records, timestamp-sorted


# ---------------------------------------------------------------------------
# Stage 1 — Embed the question
# ---------------------------------------------------------------------------

def embed_question(question: str) -> list[float]:
    """Convert a user question into a 768-dimensional query vector."""
    response = ollama.embeddings(model=config.EMBED_MODEL, prompt=question)
    return response.embedding


# ---------------------------------------------------------------------------
# Stage 2 — Semantic search
# ---------------------------------------------------------------------------

def search_frames(
    collection: chromadb.Collection,
    question_vector: list[float],
    k: int = config.TOP_K_RESULTS,
) -> list[FrameResult]:
    """Search ChromaDB for the k most relevant records (frames + transcript chunks).

    Results come back similarity-ranked. We re-sort by timestamp ascending so
    the caller receives content in the order it appeared in the video.
    """
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    frame_results: list[FrameResult] = []

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for frame_id, description, meta, distance in zip(ids, documents, metadatas, distances):
        frame_results.append(
            FrameResult(
                frame_id=frame_id,
                record_type=meta.get("record_type", "frame"),
                video_id=meta["video_id"],
                video_url=meta["video_url"],
                sequence_number=meta["sequence_number"],
                frame_index=meta["frame_index"],
                timestamp=meta["timestamp"],
                timestamp_str=meta["timestamp_str"],
                frame_path=meta["frame_path"],
                description=description,
                similarity_score=round(max(0.0, 1.0 - distance), 4),
            )
        )

    frame_results.sort(key=lambda r: r["timestamp"])
    return frame_results


# ---------------------------------------------------------------------------
# Stage 3 — Load images from disk
# ---------------------------------------------------------------------------

def load_frame_images(
    frame_results: list[FrameResult],
) -> list[tuple[FrameResult, bytes]]:
    """Load JPEG bytes for frame records. Transcript records are skipped.

    Missing files are also skipped silently — this can happen when Streamlit
    Cloud resets the container mid-session.
    """
    loaded: list[tuple[FrameResult, bytes]] = []

    for result in frame_results:
        if result.get("record_type", "frame") != "frame":
            continue
        frame_path = Path(result["frame_path"])
        if not frame_path.exists():
            continue
        with open(frame_path, "rb") as f:
            loaded.append((result, f.read()))

    return loaded


# ---------------------------------------------------------------------------
# Stage 4 — Generate answer with vision + transcript context
# ---------------------------------------------------------------------------

def answer_question(
    question: str,
    frames_with_images: list[tuple[FrameResult, bytes]],
    transcript_results: list[FrameResult] | None = None,
) -> str:
    """Send the question, transcript context, and frame images to llava:7b.

    Prompt structure:
        [intro]
        [transcript segment at MM:SS] × N   ← spoken content
        [frame label] [image] × M            ← visual content
        [question + citation instruction]

    Having both lets the model cross-reference what was said with what was
    shown on screen, producing more grounded answers than either alone.

    Falls back to a clear message only when both images and transcript are empty.
    """
    has_images = bool(frames_with_images)
    has_transcripts = bool(transcript_results)

    if not has_images and not has_transcripts:
        return (
            "No content could be loaded. "
            "This can happen if the session was reset on Streamlit Cloud. "
            "Please re-ingest the video."
        )

    prompt_parts = [
        "You are answering a question about a video. "
        "The following content is provided in chronological order."
    ]

    if has_transcripts:
        prompt_parts.append("\nTranscript (spoken words from the video):")
        for chunk in sorted(transcript_results, key=lambda r: r["timestamp"]):
            prompt_parts.append(f"[{chunk['timestamp_str']}] {chunk['description']}")

    images: list[bytes] = []
    if has_images:
        prompt_parts.append("\nVideo frames (visual content):")
        for result, img_bytes in frames_with_images:
            prompt_parts.append(f"Frame at {result['timestamp_str']}:")
            images.append(img_bytes)

    prompt_parts.append(
        f"\nQuestion: {question}\n\n"
        "Answer using all the content above — both transcript and visual frames. "
        "Reference specific timestamps when relevant (e.g., 'At 01:30...'). "
        "If the content does not contain enough information to answer, say so clearly."
    )

    full_prompt = "\n".join(prompt_parts)

    message: dict = {"role": "user", "content": full_prompt}
    if images:
        message["images"] = images

    response = ollama.chat(
        model=config.VISION_MODEL,
        messages=[message],
    )

    return response.message.content.strip()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def query(
    collection: chromadb.Collection,
    question: str,
    k: int = config.TOP_K_RESULTS,
) -> QueryResult:
    """Run the full query pipeline for a user question.

    Stages: embed → search → split by type → load images → visual+text answer.

    The search retrieves whichever records are most semantically similar to the
    question — frames, transcript chunks, or a mix. The orchestrator routes them
    to the right part of the prompt so the model gets maximum context.
    """
    question_vector = embed_question(question)
    all_results = search_frames(collection, question_vector, k=k)

    frame_results = [r for r in all_results if r.get("record_type", "frame") == "frame"]
    transcript_results = [r for r in all_results if r.get("record_type") == "transcript"]

    frames_with_images = load_frame_images(frame_results)
    answer = answer_question(question, frames_with_images, transcript_results)

    return QueryResult(
        answer=answer,
        sources=all_results,
    )
