"""
End-to-end smoke test — uses local Ollama models, no API key needed.

This is NOT a pytest file. Run it directly:

    python scripts/smoke_test.py

It will:
    1. Download a short YouTube video (~1-2 min)
    2. Extract frames (1 per 30s)
    3. Download and parse auto-generated captions
    4. Describe each frame with llava:7b (you'll see the descriptions)
    5. Embed frame descriptions and store in ChromaDB (record_type="frame")
    6. Embed transcript chunks and store in ChromaDB (record_type="transcript")
    7. Ask 3 sample questions — semantic search retrieves a mix of frames and
       transcript chunks; llava answers using both visual and spoken context

Watch the terminal output — every stage prints what it's doing and what it got back.
This is the best way to understand what each component actually does.

Requirements:
    - Ollama running locally:  ollama serve
    - Models pulled:           ollama pull llava:7b && ollama pull nomic-embed-text
    - Internet connection (downloads ~10MB of video)
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

os.environ["CHROMA_TELEMETRY"] = "false"

import chromadb
import ollama

from src import config
from src.ingest import (
    download_video,
    extract_frames,
    download_transcript,
    _parse_vtt,
    describe_frame,
    embed_text,
)
from src.query import query, embed_question, search_frames
from src.utils import build_frame_id, build_transcript_id

# ─────────────────────────────────────────────────────────
#  CONFIG — swap these to test with a different video
# ─────────────────────────────────────────────────────────

TEST_URL = "https://www.youtube.com/watch?v=jcgaNrC4ElU"

SAMPLE_QUESTIONS = [
    "What is the main topic shown in this video?",
    "Describe what you see on screen in the first frame.",
    "What visual elements or text appear in the frames?",
    "What topics or concepts were discussed or explained in this video?",
]

SEPARATOR = "─" * 60


def section(title: str) -> None:
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


def check_ollama() -> None:
    try:
        models = ollama.list()
        model_names = [m.model for m in models.models]
        print(f"  Ollama running — {len(model_names)} models available")

        for required in [config.VISION_MODEL, config.EMBED_MODEL]:
            matched = any(required in name for name in model_names)
            status = "✓" if matched else "✗ MISSING"
            print(f"  {status}  {required}")
            if not matched:
                print(f"\n  Run:  ollama pull {required}")
                sys.exit(1)
    except Exception as exc:
        print(f"  ERROR: Cannot connect to Ollama: {exc}")
        print("  Start Ollama with:  ollama serve")
        sys.exit(1)


def _run_question(collection: chromadb.Collection, q_text: str) -> None:
    """Run one question through the full query pipeline and print all steps."""
    print(f"\n  Question: {q_text}")
    print("  " + "·" * 40)

    print("  Embedding question... ", end="", flush=True)
    q_vector = embed_question(q_text)
    print(f"done ({len(q_vector)}-dim)")

    print("  Searching ChromaDB... ", end="", flush=True)
    results = search_frames(collection, q_vector, k=config.TOP_K_RESULTS)
    print(f"found {len(results)} records")
    for r in results:
        preview = r["description"][:55]
        print(f"    [{r['record_type']:10s}] t={r['timestamp_str']}  "
              f"score={r['similarity_score']:.3f}  {preview}...")

    print("  Asking llava to answer... ", end="", flush=True)
    result = query(collection, q_text)
    print("done")

    print(f"\n  Answer:\n  {result['answer']}")

    frame_srcs = [s for s in result["sources"] if s["record_type"] == "frame"]
    trans_srcs = [s for s in result["sources"] if s["record_type"] == "transcript"]
    print(f"\n  Sources: {len(frame_srcs)} frame(s), {len(trans_srcs)} transcript chunk(s)")
    for src in result["sources"]:
        print(f"    [{src['record_type']:10s}] t={src['timestamp_str']}  "
              f"score={src['similarity_score']:.3f}")
    print()


def main() -> None:
    print("\n" + "═" * 60)
    print("  VIDEO RAG — End-to-End Smoke Test (Ollama)")
    print("═" * 60)

    # ── Preflight ──────────────────────────────────────────
    section("PREFLIGHT — Checking Ollama")
    check_ollama()

    db = chromadb.EphemeralClient()
    collection = db.get_or_create_collection(
        name="smoke_test",
        metadata={"hnsw:space": "cosine"},
    )
    print("  ChromaDB EphemeralClient created OK")

    # Use a visible folder so you can open files in Finder after the run.
    work_dir = Path(__file__).parent.parent / "smoke_test_output"
    work_dir.mkdir(exist_ok=True)
    print(f"  Work directory: {work_dir}")
    print(f"  Open in Finder: open '{work_dir}'")

    # ── Stage 1: Download video ───────────────────────────
    section("STAGE 1 — Downloading video")
    print(f"  URL: {TEST_URL}")
    start = time.time()
    video_path, video_id = download_video(TEST_URL, work_dir / "videos")
    elapsed = time.time() - start
    print(f"  ✓ Downloaded in {elapsed:.1f}s")
    print(f"  Video ID : {video_id}")
    print(f"  File     : {video_path}")
    print(f"  Size     : {video_path.stat().st_size / 1_000_000:.1f} MB")

    # ── Stage 2: Extract frames ───────────────────────────
    section("STAGE 2 — Extracting frames")
    print(f"  Interval : 1 frame every {config.FRAME_INTERVAL_SECONDS}s")
    frames = extract_frames(video_path, video_id, work_dir / "frames")
    print(f"\n  Extracted {len(frames)} frames:")
    for f in frames:
        print(f"    seq={f['sequence_number']}  t={f['timestamp_str']}  "
              f"frame_idx={f['frame_index']}  file={f['path'].name}")

    # ── Stage 3: Download and parse captions ─────────────
    section("STAGE 3 — Downloading captions (YouTube auto-generated)")
    vtt_path = download_transcript(TEST_URL, video_id, work_dir / "transcripts")

    transcript_chunks = []
    if vtt_path:
        print(f"  ✓ VTT file: {vtt_path.name}")
        transcript_chunks = _parse_vtt(
            vtt_path, video_id, TEST_URL, config.TRANSCRIPT_CHUNK_SECONDS
        )
        print(f"  ✓ Parsed into {len(transcript_chunks)} chunks "
              f"({config.TRANSCRIPT_CHUNK_SECONDS}s each)")
        print("\n  First 3 chunks:")
        for chunk in transcript_chunks[:3]:
            preview = chunk["text"][:80].replace("\n", " ")
            print(f"    [{chunk['timestamp_str']}] {preview}...")
    else:
        print("  No captions found for this video — will index frames only.")
        print("  (Audio content won't be searchable — try a video with auto-captions)")

    # ── Stage 4: Describe each frame ──────────────────────
    section("STAGE 4 — Describing frames with llava:7b")
    descriptions: list[str] = []

    for i, frame in enumerate(frames):
        print(f"\n  [{i+1}/{len(frames)}] t={frame['timestamp_str']}")
        print(f"  File: {frame['path'].name}")
        print(f"  Calling {config.VISION_MODEL}... ", end="", flush=True)

        start = time.time()
        description = describe_frame(frame["path"])
        elapsed = time.time() - start

        descriptions.append(description)
        print(f"done in {elapsed:.1f}s")
        print(f"\n  Description:\n  {description}\n")

    # ── Stage 5: Embed frame descriptions ────────────────
    section("STAGE 5 — Embedding frame descriptions → ChromaDB")

    for i, (frame, description) in enumerate(zip(frames, descriptions)):
        frame["video_url"] = TEST_URL
        print(f"  [{i+1}/{len(frames)}] t={frame['timestamp_str']} — embedding... ", end="", flush=True)
        vector = embed_text(description)
        print(f"done ({len(vector)}-dim)")

        collection.add(
            ids=[build_frame_id(video_id, frame["frame_index"])],
            embeddings=[vector],
            documents=[description],
            metadatas=[{
                "record_type": "frame",
                "video_id": video_id,
                "video_url": TEST_URL,
                "sequence_number": frame["sequence_number"],
                "frame_index": frame["frame_index"],
                "timestamp": frame["timestamp"],
                "timestamp_str": frame["timestamp_str"],
                "frame_path": str(frame["path"]),
            }],
        )

    print(f"\n  ✓ {len(frames)} frame records stored")

    # ── Stage 6: Embed transcript chunks ─────────────────
    if transcript_chunks:
        section("STAGE 6 — Embedding caption chunks → ChromaDB")

        for i, chunk in enumerate(transcript_chunks):
            print(f"  [{i+1}/{len(transcript_chunks)}] t={chunk['timestamp_str']} — embedding... ",
                  end="", flush=True)
            vector = embed_text(chunk["text"])
            print(f"done ({len(vector)}-dim)")

            collection.add(
                ids=[build_transcript_id(video_id, chunk["start_time"])],
                embeddings=[vector],
                documents=[chunk["text"]],
                metadatas=[{
                    "record_type": "transcript",
                    "video_id": video_id,
                    "video_url": TEST_URL,
                    "timestamp": chunk["start_time"],
                    "timestamp_str": chunk["timestamp_str"],
                    "frame_path": "",
                    "sequence_number": i,
                    "frame_index": -1,
                }],
            )

        print(f"\n  ✓ {len(transcript_chunks)} transcript records stored")
    else:
        section("STAGE 6 — Skipped (no captions available)")

    total_stored = collection.count()
    print(f"\n  Total ChromaDB records: {total_stored} "
          f"({len(frames)} frames + {len(transcript_chunks)} transcript chunks)")

    # ── Stage 7: Query ────────────────────────────────────
    section("STAGE 7 — Querying (semantic search + visual + transcript answer)")

    for q_text in SAMPLE_QUESTIONS:
        _run_question(collection, q_text)
        time.sleep(1)

    # ── Summary ───────────────────────────────────────────
    section("SMOKE TEST COMPLETE")
    print(f"  Video ID          : {video_id}")
    print(f"  Frames indexed    : {len(frames)}")
    print(f"  Transcript chunks : {len(transcript_chunks)}")
    print(f"  Total ChromaDB    : {collection.count()} records")
    print(f"  Questions asked   : {len(SAMPLE_QUESTIONS)}")
    print(f"  Work dir          : {work_dir}")
    print()
    print("  All stages passed. The pipeline is working end-to-end.")
    print()


if __name__ == "__main__":
    main()
