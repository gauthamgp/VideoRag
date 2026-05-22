"""
Ingestion pipeline: YouTube URL → searchable ChromaDB index.

Pipeline stages (run once per video):
    1. download_video()     — yt-dlp pulls the video to local disk
    2. extract_frames()     — OpenCV samples one JPEG every N seconds
    3. download_transcript()— yt-dlp pulls auto-generated captions (VTT)
    4. _parse_vtt()         — chunks caption text into 30s windows
    5. describe_frame()     — llava:7b describes what it sees in each frame
    6. embed_text()         — nomic-embed-text converts text to a 768-dim vector
    7. ChromaDB.add()       — vector + metadata stored for semantic search
       • record_type="frame"      — one record per extracted frame
       • record_type="transcript" — one record per caption chunk
    8. ingest()             — orchestrator that runs all stages

Design principles:
    - Two record types coexist in one ChromaDB collection. At query time,
      semantic search retrieves the most relevant records regardless of type.
      The query pipeline then routes frames to visual answering and transcript
      chunks to text context — giving both audio and visual coverage.
    - download_transcript is best-effort: missing captions never abort ingest.
    - collection is injected so the caller can reuse it across ingest + query.
    - progress_callback decouples progress reporting from any UI framework.
    - is_video_indexed() makes the pipeline idempotent — same URL twice is a no-op.
"""

import os
import re
from pathlib import Path
from typing import Callable, TypedDict

import cv2
import ollama
import yt_dlp

from src import config
from src.utils import (
    build_frame_id,
    build_frame_filename,
    build_transcript_id,
    format_timestamp,
)

# Must be set before chromadb is imported anywhere in the process.
os.environ["CHROMA_TELEMETRY"] = "false"
import chromadb  # noqa: E402


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class FrameRecord(TypedDict):
    """All information about one extracted frame."""
    video_id: str
    video_url: str
    frame_index: int
    sequence_number: int
    timestamp: float
    timestamp_str: str
    path: Path


class TranscriptChunk(TypedDict):
    """One time-windowed chunk of caption text."""
    video_id: str
    video_url: str
    start_time: float    # seconds from video start
    end_time: float
    timestamp_str: str   # "MM:SS" of start_time
    text: str            # all caption lines in this window, joined


# ---------------------------------------------------------------------------
# Stage 1 — Download video
# ---------------------------------------------------------------------------

def download_video(url: str, videos_dir: Path) -> tuple[Path, str]:
    """Download a YouTube video and return (local_file_path, video_id)."""
    videos_dir.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "format": config.VIDEO_FORMAT,
        "outtmpl": str(videos_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video_id: str = info["id"]
        ext: str = info.get("ext", "mp4")
        video_path = videos_dir / f"{video_id}.{ext}"

    return video_path, video_id


# ---------------------------------------------------------------------------
# Stage 2 — Frame extraction
# ---------------------------------------------------------------------------

def extract_frames(
    video_path: Path,
    video_id: str,
    frames_dir: Path,
    interval_seconds: int = config.FRAME_INTERVAL_SECONDS,
) -> list[FrameRecord]:
    """Extract one JPEG frame every `interval_seconds` from the video."""
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps: float = cap.get(cv2.CAP_PROP_FPS)
    total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration: float = total_frames / fps if fps > 0 else 0

    print(f"  Video: {duration:.0f}s at {fps:.1f} fps")

    frame_interval: int = max(1, int(fps * interval_seconds))

    extracted: list[FrameRecord] = []
    frame_idx: int = 0
    sequence_number: int = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / fps if fps > 0 else 0.0
            frame_path = frames_dir / build_frame_filename(video_id, frame_idx)

            cv2.imwrite(
                str(frame_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY],
            )

            extracted.append(
                FrameRecord(
                    video_id=video_id,
                    video_url="",
                    frame_index=frame_idx,
                    sequence_number=sequence_number,
                    timestamp=timestamp,
                    timestamp_str=format_timestamp(timestamp),
                    path=frame_path,
                )
            )
            sequence_number += 1

        frame_idx += 1

    cap.release()
    print(f"  Extracted {len(extracted)} frames")
    return extracted


# ---------------------------------------------------------------------------
# Stage 3 — Transcript download and parsing
# ---------------------------------------------------------------------------

def download_transcript(url: str, video_id: str, transcripts_dir: Path) -> Path | None:
    """Download auto-generated YouTube captions as a VTT file.

    Returns the path to the .en.vtt file if captions are available,
    or None if the video has no English captions. Never raises — the
    transcript is supplemental and its absence should not abort ingest.

    Args:
        url:             YouTube URL.
        video_id:        YouTube video ID (used for the output filename).
        transcripts_dir: Directory to save the VTT file. Created if absent.

    Returns:
        Path to the downloaded .en.vtt file, or None.
    """
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "writeautomaticsub": True,  # auto-generated captions (most videos)
        "writesubtitles": True,     # manual captions (fallback)
        "subtitleslangs": ["en"],
        "subtitlesformat": "vtt",
        "skip_download": True,      # only the subtitle file, not the video again
        "quiet": True,
        "no_warnings": True,
        "outtmpl": str(transcripts_dir / video_id),
        "noplaylist": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except Exception:
        return None

    vtt_path = transcripts_dir / f"{video_id}.en.vtt"
    return vtt_path if vtt_path.exists() else None


def _parse_vtt(
    vtt_path: Path,
    video_id: str,
    video_url: str,
    chunk_seconds: int,
) -> list[TranscriptChunk]:
    """Parse a YouTube VTT subtitle file into fixed-duration text chunks.

    YouTube's auto-generated VTT has two quirks this parser handles:
      1. Sliding-window duplicates — the same sentence appears in several
         consecutive cue blocks as words are added one by one. We deduplicate
         by skipping any cue whose full text matches the previous cue.
      2. Inline timestamp tags — <00:00:02.800><c>word</c> style markers
         are stripped with a regex before the text is used.

    After deduplication, cues are grouped into `chunk_seconds`-wide windows.
    Each window becomes one TranscriptChunk that is embedded and stored as a
    single ChromaDB record — giving the query pipeline a meaningful unit to
    retrieve rather than individual two-second subtitle fragments.

    Args:
        vtt_path:      Path to the .vtt file.
        video_id:      YouTube video ID.
        video_url:     Original URL (stored in metadata for citations).
        chunk_seconds: Width of each time window in seconds.

    Returns:
        List of TranscriptChunk in chronological order.
    """
    content = vtt_path.read_text(encoding="utf-8", errors="replace")

    # Collect (start_seconds, clean_text) for each cue block
    cues: list[tuple[float, str]] = []
    prev_text: str = ""

    for block in re.split(r"\n\n+", content):
        block = block.strip()
        if "-->" not in block:
            continue

        lines = block.splitlines()
        ts_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if ts_idx is None:
            continue

        start_str = lines[ts_idx].split("-->")[0].strip()
        raw_text = " ".join(lines[ts_idx + 1:])

        # Strip VTT inline tags: <00:00:02.800>, <c>, </c>
        clean = re.sub(r"<[^>]+>", "", raw_text).strip()
        if not clean or clean == prev_text:
            continue
        prev_text = clean

        # Parse HH:MM:SS.mmm → float seconds
        parts = start_str.split(":")
        try:
            seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        except (ValueError, IndexError):
            continue

        cues.append((seconds, clean))

    if not cues:
        return []

    # Group cues into fixed-width time windows
    chunks: list[TranscriptChunk] = []
    window_start = cues[0][0]
    bucket: list[str] = []

    for t, text in cues:
        if t >= window_start + chunk_seconds and bucket:
            chunks.append(TranscriptChunk(
                video_id=video_id,
                video_url=video_url,
                start_time=window_start,
                end_time=t,
                timestamp_str=format_timestamp(window_start),
                text=" ".join(bucket),
            ))
            window_start = t
            bucket = []
        bucket.append(text)

    if bucket:
        chunks.append(TranscriptChunk(
            video_id=video_id,
            video_url=video_url,
            start_time=window_start,
            end_time=cues[-1][0],
            timestamp_str=format_timestamp(window_start),
            text=" ".join(bucket),
        ))

    return chunks


# ---------------------------------------------------------------------------
# Stage 4 — Vision description
# ---------------------------------------------------------------------------

def describe_frame(frame_path: Path) -> str:
    """Send a frame to llava:7b and get a detailed text description."""
    with open(frame_path, "rb") as f:
        img_bytes = f.read()

    prompt = (
        "Describe this video frame in detail. Include: "
        "any text visible on screen such as whiteboards, slides, terminals, or code; "
        "any diagrams, charts, or visual elements; "
        "what is happening in the scene; "
        "and any tools or interfaces visible. "
        "Be specific and thorough. Write 3-5 sentences."
    )

    response = ollama.chat(
        model=config.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [img_bytes],
        }],
    )

    return response.message.content.strip()


# ---------------------------------------------------------------------------
# Stage 5 — Embedding
# ---------------------------------------------------------------------------

def embed_text(text: str) -> list[float]:
    """Convert text into a 768-dimensional embedding vector using nomic-embed-text."""
    response = ollama.embeddings(model=config.EMBED_MODEL, prompt=text)
    return response.embedding


# ---------------------------------------------------------------------------
# Re-ingest guard
# ---------------------------------------------------------------------------

def is_video_indexed(collection: chromadb.Collection, video_id: str) -> bool:
    """Return True if this video_id already has records in the collection."""
    results = collection.get(
        where={"video_id": video_id},
        limit=1,
    )
    return len(results["ids"]) > 0


def _reconstruct_frames(
    collection: chromadb.Collection,
    video_id: str,
) -> list[FrameRecord]:
    """Rebuild the FrameRecord list from metadata already stored in ChromaDB.

    Filters to record_type=="frame" so transcript chunks are excluded.
    Uses .get("record_type", "frame") for backward compatibility with
    collections indexed before the transcript field was added.
    """
    results = collection.get(where={"video_id": video_id})
    frames: list[FrameRecord] = []

    for meta in results["metadatas"]:
        if meta.get("record_type", "frame") != "frame":
            continue
        frames.append(
            FrameRecord(
                video_id=meta["video_id"],
                video_url=meta["video_url"],
                frame_index=meta["frame_index"],
                sequence_number=meta["sequence_number"],
                timestamp=meta["timestamp"],
                timestamp_str=meta["timestamp_str"],
                path=Path(meta["frame_path"]),
            )
        )

    return sorted(frames, key=lambda f: f["sequence_number"])


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def ingest(
    url: str,
    work_dir: Path,
    collection: chromadb.Collection,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[FrameRecord]:
    """Run the full ingestion pipeline for a YouTube URL.

    Stages: download video → extract frames → download captions →
            describe frames → embed frames → embed transcript chunks →
            store everything in ChromaDB.

    Both frame descriptions and transcript chunks land in the same collection
    with a record_type field ("frame" or "transcript") so the query pipeline
    can route them correctly at retrieval time.

    If the video was already ingested, skips all work and returns cached frames.

    Args:
        url:               YouTube URL to ingest.
        work_dir:          Session-specific directory for videos/, frames/,
                           and transcripts/ subdirectories.
        collection:        ChromaDB collection to store vectors into.
        progress_callback: Optional fn(current, total, message) per frame.

    Returns:
        List of FrameRecord in chronological order.
    """
    from src.utils import extract_video_id
    video_id = extract_video_id(url)

    if is_video_indexed(collection, video_id):
        print(f"  Video {video_id} already indexed — skipping.")
        return _reconstruct_frames(collection, video_id)

    # --- Stage 1: Download video ---
    print("  Downloading video...")
    video_path, video_id = download_video(url, work_dir / "videos")
    print(f"  Saved to {video_path}")

    # --- Stage 2: Extract frames ---
    print(f"\n  Extracting frames (1 per {config.FRAME_INTERVAL_SECONDS}s)...")
    frames = extract_frames(video_path, video_id, work_dir / "frames")
    for frame in frames:
        frame["video_url"] = url

    # --- Stage 3: Download transcript (best-effort) ---
    print("\n  Downloading captions...")
    vtt_path = download_transcript(url, video_id, work_dir / "transcripts")
    transcript_chunks: list[TranscriptChunk] = []
    if vtt_path:
        transcript_chunks = _parse_vtt(
            vtt_path, video_id, url, config.TRANSCRIPT_CHUNK_SECONDS
        )
        print(f"  ✓ {len(transcript_chunks)} caption chunks parsed")
    else:
        print("  No captions found — indexing frames only")

    # --- Stage 4: Describe frames → embed → store ---
    print("\n  Describing and indexing frames...")

    for i, frame in enumerate(frames):
        if progress_callback:
            progress_callback(i + 1, len(frames), frame["timestamp_str"])
        else:
            print(
                f"  [{i+1}/{len(frames)}] t={frame['timestamp_str']} - describing...",
                end="",
                flush=True,
            )

        description = describe_frame(frame["path"])
        vector = embed_text(description)

        collection.add(
            ids=[build_frame_id(video_id, frame["frame_index"])],
            embeddings=[vector],
            documents=[description],
            metadatas=[{
                "record_type": "frame",
                "video_id": video_id,
                "video_url": url,
                "sequence_number": frame["sequence_number"],
                "frame_index": frame["frame_index"],
                "timestamp": frame["timestamp"],
                "timestamp_str": frame["timestamp_str"],
                "frame_path": str(frame["path"]),
            }],
        )

        if not progress_callback:
            print(" done.")

    # --- Stage 5: Embed transcript chunks → store ---
    if transcript_chunks:
        print("\n  Embedding caption chunks...")
        for i, chunk in enumerate(transcript_chunks):
            print(
                f"  [{i+1}/{len(transcript_chunks)}] t={chunk['timestamp_str']} - embedding...",
                end="",
                flush=True,
            )
            vector = embed_text(chunk["text"])
            collection.add(
                ids=[build_transcript_id(video_id, chunk["start_time"])],
                embeddings=[vector],
                documents=[chunk["text"]],
                metadatas=[{
                    "record_type": "transcript",
                    "video_id": video_id,
                    "video_url": url,
                    "timestamp": chunk["start_time"],
                    "timestamp_str": chunk["timestamp_str"],
                    "frame_path": "",
                    "sequence_number": i,
                    "frame_index": -1,
                }],
            )
            print(" done.")

    print(
        f"\n  Indexed {len(frames)} frames + {len(transcript_chunks)} caption chunks"
    )
    return frames
