"""
Central configuration for Video RAG.

Every tunable value lives here. Change one number, it flows everywhere.
Import pattern:  from src import config  then use  config.VISION_MODEL etc.

All models run locally via Ollama — no API keys or rate limits.
Requires Ollama running at localhost:11434 with the models pulled:
    ollama pull llava:7b
    ollama pull nomic-embed-text
"""

import os
from pathlib import Path


# ---------------------------------------------------------------------------
# Models
#
# Override via environment variables without touching code:
#   VISION_MODEL=llava:13b        ← larger, slower, more accurate
#   VISION_MODEL=llava:7b         ← default, good quality / speed balance
#   EMBED_MODEL=nomic-embed-text  ← default, 768-dim, fast
#
# EMBED_DIM must match the model's output dimension.
# Do NOT change EMBED_DIM mid-project — switching invalidates all stored vectors.
# ---------------------------------------------------------------------------
VISION_MODEL: str = os.environ.get("VISION_MODEL", "llava:7b")
EMBED_MODEL: str = os.environ.get("EMBED_MODEL", "nomic-embed-text")
EMBED_DIM: int = 768  # nomic-embed-text output dimension


# ---------------------------------------------------------------------------
# Frame extraction and transcript chunking
# ---------------------------------------------------------------------------
FRAME_INTERVAL_SECONDS: int = int(os.environ.get("FRAME_INTERVAL_SECONDS", "30"))
# Transcript text is grouped into windows of this many seconds before embedding.
# Matching FRAME_INTERVAL_SECONDS keeps captions and frames temporally aligned.
TRANSCRIPT_CHUNK_SECONDS: int = int(os.environ.get("TRANSCRIPT_CHUNK_SECONDS", "30"))
JPEG_QUALITY: int = 85

# yt-dlp format string: prefer 720p MP4; fall back to best available ≤720p
VIDEO_FORMAT: str = "bestvideo[height<=720][ext=mp4]/best[height<=720]"


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------
COLLECTION_NAME: str = "video_frames"
TOP_K_RESULTS: int = int(os.environ.get("TOP_K_RESULTS", "6"))


# ---------------------------------------------------------------------------
# File paths  (created automatically by the pipeline — do not mkdir manually)
# ---------------------------------------------------------------------------
FRAMES_DIR: Path = Path("frames")
VIDEOS_DIR: Path = Path("videos")
