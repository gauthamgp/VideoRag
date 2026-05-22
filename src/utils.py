"""
Shared utility helpers used by both ingest.py and query.py.

Nothing AI, nothing database — pure functions with no side effects.
All functions are deterministic: same input always produces same output.
"""

from urllib.parse import urlparse, parse_qs


def format_timestamp(seconds: float) -> str:
    """Convert a float number of seconds into MM:SS display string.

    Examples:
        format_timestamp(0.0)   → "00:00"
        format_timestamp(90.0)  → "01:30"
        format_timestamp(3661)  → "61:01"  (no hours component — keeps it compact)
    """
    total_seconds = int(seconds)
    minutes = total_seconds // 60
    secs = total_seconds % 60
    return f"{minutes:02d}:{secs:02d}"


def extract_video_id(url: str) -> str:
    """Extract the YouTube video ID from any common URL format.

    Handles:
        https://www.youtube.com/watch?v=dQw4w9WgXcQ
        https://youtube.com/watch?v=dQw4w9WgXcQ&list=PL...
        https://youtu.be/dQw4w9WgXcQ
        https://youtu.be/dQw4w9WgXcQ?t=30

    Returns the 11-character video ID string.
    Raises ValueError if the URL does not contain a recognisable video ID.
    """
    parsed = urlparse(url)

    # Standard watch URL: youtube.com/watch?v=<id>
    if parsed.netloc in ("www.youtube.com", "youtube.com"):
        params = parse_qs(parsed.query)
        ids = params.get("v", [])
        if ids:
            return ids[0]

    # Short URL: youtu.be/<id>
    if parsed.netloc in ("youtu.be",):
        video_id = parsed.path.lstrip("/")
        if video_id:
            return video_id

    raise ValueError(
        f"Could not extract a YouTube video ID from URL: {url!r}\n"
        "Expected formats:\n"
        "  https://youtube.com/watch?v=<id>\n"
        "  https://youtu.be/<id>"
    )


def build_frame_id(video_id: str, frame_index: int) -> str:
    """Build the unique ChromaDB record ID for a frame.

    Format:  <video_id>_frame_<frame_index:06d>
    Example: dQw4w9WgXcQ_frame_000900

    The zero-padding to 6 digits ensures lexicographic sort == chronological sort,
    which matters when iterating ChromaDB results in sequence order.
    """
    return f"{video_id}_frame_{frame_index:06d}"


def build_frame_filename(video_id: str, frame_index: int) -> str:
    """Build the JPEG filename for a frame stored on disk.

    Format:  <video_id>_frame_<frame_index:06d>.jpg
    Example: dQw4w9WgXcQ_frame_000900.jpg

    Uses the same padding convention as build_frame_id so filenames
    and ChromaDB IDs always match — the .jpg extension is the only difference.
    """
    return f"{build_frame_id(video_id, frame_index)}.jpg"


def build_transcript_id(video_id: str, start_seconds: float) -> str:
    """Build the unique ChromaDB record ID for a transcript chunk.

    Format:  <video_id>_transcript_<start_seconds:06d>
    Example: dQw4w9WgXcQ_transcript_000030

    The _transcript_ infix distinguishes these from _frame_ IDs in the same
    collection, making it safe to store both types under one roof.
    """
    return f"{video_id}_transcript_{int(start_seconds):06d}"
