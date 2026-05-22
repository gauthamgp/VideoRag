# Video RAG — AI That Sees and Hears YouTube

A production-grade Visual + Audio RAG system that takes a YouTube URL, watches the video frame by frame, uses a local vision model to describe each frame, downloads auto-generated captions, and answers questions grounded in both what the AI *sees* and what was *said*.

Runs entirely on your machine — no API keys, no cloud costs.

## Live Demo

> Deploy link will appear here after deployment.

## Why Visual + Audio RAG?

Most YouTube AI tools extract only the transcript — what was *said*. This misses anything visual:

| Question | Transcript RAG | This system |
|----------|---------------|-------------|
| "What's on the whiteboard?" | ✗ Cannot answer | ✓ Reads it from the frame |
| "What libraries were imported?" | ✗ Cannot answer | ✓ Reads the code on screen |
| "Describe the diagram shown" | ✗ Cannot answer | ✓ Describes it visually |
| "What did the speaker say at 01:30?" | ✓ Works | ✓ Works (from captions) |

This system combines both: **frames for visual content, captions for spoken content**, retrieved together by semantic search.

## Architecture

### Ingestion (runs once per video)

```
YouTube URL
    │
    ├─► [yt-dlp] ──────────── download 720p MP4
    │       │
    │       └─► [OpenCV] ──── extract 1 JPEG frame every 30s
    │
    └─► [yt-dlp] ──────────── download auto-generated captions (VTT)
            │
            └─► parse into 30s text chunks

[llava:7b] ── describe each frame → text
[nomic-embed-text] ── embed frame descriptions → 768-dim vectors → ChromaDB (record_type="frame")
[nomic-embed-text] ── embed caption chunks    → 768-dim vectors → ChromaDB (record_type="transcript")
```

### Query (runs on every question)

```
User question
    │
    ▼
[nomic-embed-text] ── embed question → 768-dim vector
    │
    ▼
[ChromaDB] ── semantic search → top-K records (frames + transcript chunks, mixed)
    │
    ├─► frame records    → load JPEG from disk → images
    └─► transcript records → caption text → prompt context
    │
    ▼
[llava:7b] ── question + transcript text + frame images → grounded answer
```

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-red)
![Ollama](https://img.shields.io/badge/Ollama-local-black)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.6.3-green)

| Component | Role |
|-----------|------|
| `yt-dlp` | Download YouTube video (720p MP4) and auto-generated captions (VTT) |
| `opencv-python-headless` | Extract one JPEG frame every N seconds |
| `ollama` + `llava:7b` | Describe each frame visually; generate grounded answers |
| `ollama` + `nomic-embed-text` | 768-dim semantic embeddings (no API key needed) |
| `chromadb` | Local in-memory vector database — frame and transcript records in one collection |
| `streamlit` | Web UI with progress tracking and chat interface |

## Quickstart

### Prerequisites

1. Install [Ollama](https://ollama.ai) and pull the required models:

```bash
ollama serve
ollama pull llava:7b
ollama pull nomic-embed-text
```

2. Install [ffmpeg](https://ffmpeg.org) (needed by yt-dlp for video merging):

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

### Run the app

```bash
git clone <this-repo>
cd video-rag

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the app (Ollama must be running)
streamlit run app.py
```

Open http://localhost:8501, paste a YouTube URL, click **Analyze**, then ask questions.

### Run the smoke test

The smoke test exercises the full pipeline end-to-end and prints every stage:

```bash
python scripts/smoke_test.py
```

Output files (frames, video, VTT) are saved to `smoke_test_output/` so you can inspect them.

### Run tests

```bash
pytest tests/
```

87 tests, all mocked — no Ollama required to run the test suite.

## Project Structure

```
video-rag/
├── app.py                  # Streamlit UI entry point
├── src/
│   ├── config.py           # All settings in one place (env-overridable)
│   ├── ingest.py           # Download → extract frames → download captions →
│   │                       #   describe frames → embed → store in ChromaDB
│   ├── query.py            # Embed question → semantic search → load images →
│   │                       #   visual + transcript answer
│   └── utils.py            # Timestamp formatting, ID builders, URL parsing
├── tests/
│   ├── test_config.py
│   ├── test_ingest.py
│   ├── test_query.py
│   └── test_utils.py
├── scripts/
│   └── smoke_test.py       # End-to-end pipeline test, no pytest
├── requirements.txt        # Pinned deps
└── packages.txt            # System deps (ffmpeg) for cloud deployment
```

## Tuning

All knobs are in `src/config.py` and can be overridden with environment variables:

| Setting | Default | Effect |
|---------|---------|--------|
| `FRAME_INTERVAL_SECONDS` | 30 | Seconds between extracted frames — lower = more frames, slower ingest |
| `TOP_K_RESULTS` | 6 | Records retrieved per question (frames + transcript chunks combined) |
| `TRANSCRIPT_CHUNK_SECONDS` | 30 | Width of each caption time window before embedding |
| `VISION_MODEL` | `llava:7b` | Any Ollama vision model (e.g. `llava:13b` for higher quality) |
| `EMBED_MODEL` | `nomic-embed-text` | Any Ollama embedding model |
| `JPEG_QUALITY` | 85 | JPEG compression for extracted frames |

Example override:

```bash
VISION_MODEL=llava:13b FRAME_INTERVAL_SECONDS=15 streamlit run app.py
```
