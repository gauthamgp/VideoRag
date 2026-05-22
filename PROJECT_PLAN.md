# Video RAG — Project Plan & SOP

> **Goal**: Build a production-grade Visual + Audio RAG system that takes a YouTube URL, understands the video frame by frame using a local vision model, downloads auto-generated captions, indexes both in ChromaDB, and exposes an interactive Q&A interface via Streamlit.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Why Visual + Audio RAG](#2-why-visual--audio-rag)
3. [System Architecture](#3-system-architecture)
4. [Tech Stack & Rationale](#4-tech-stack--rationale)
5. [Directory Structure](#5-directory-structure)
6. [Implementation Phases](#6-implementation-phases)
7. [Streamlit Cloud Deployment SOP](#7-streamlit-cloud-deployment-sop)
8. [GitHub Portfolio Setup](#8-github-portfolio-setup)
9. [Tuning Knobs](#9-tuning-knobs)
10. [Common Errors & Fixes](#10-common-errors--fixes)

---

## 1. Project Overview

### What It Does

| Input | Process | Output |
|-------|---------|--------|
| YouTube URL | Download → Extract frames → Describe with vision AI → Embed → Store | Searchable visual + audio index |
| User question | Embed → Semantic search → Load frames + captions → Vision AI answers | Grounded answer with citations |

### Key Properties
- **Zero API cost**: runs entirely on local Ollama models — no keys, no quotas, no billing
- **Hybrid retrieval**: frames and caption chunks coexist in one ChromaDB collection; semantic search retrieves both
- **Visual grounding**: final answer always uses real JPEG frames, not just stored descriptions
- **One-command run**: `streamlit run app.py`

---

## 2. Why Visual + Audio RAG

| Question | Transcript-only RAG | This system |
|----------|-------------------|-------------|
| "What's on the whiteboard?" | ✗ Cannot answer | ✓ Reads it from the frame |
| "What libraries were imported?" | ✗ Cannot answer | ✓ Reads the code on screen |
| "Describe the diagram" | ✗ Cannot answer | ✓ Describes it from the image |
| "What did the speaker say?" | ✓ Works | ✓ Works (from caption chunks) |

Visual-only RAG is blind to spoken content; transcript-only RAG is blind to anything shown on screen. This system indexes both.

---

## 3. System Architecture

### Ingestion Pipeline *(runs once per video)*

```
YouTube URL
    │
    ├─► [yt-dlp] ──────────── download 720p MP4
    │       │
    │       └─► [OpenCV] ──── extract 1 JPEG every FRAME_INTERVAL_SECONDS
    │
    └─► [yt-dlp] ──────────── download auto-generated captions (VTT)
            │
            └─► _parse_vtt() ── chunk into TRANSCRIPT_CHUNK_SECONDS windows

[llava:7b] ── describe each frame → text
[nomic-embed-text] ── embed descriptions → 768-dim vectors
                   → ChromaDB  record_type="frame"

[nomic-embed-text] ── embed caption chunks → 768-dim vectors
                   → ChromaDB  record_type="transcript"
```

### Query Pipeline *(runs on every question)*

```
User Question
    │
    ▼
[nomic-embed-text] ── embed → 768-dim query vector
    │
    ▼
[ChromaDB] ── cosine search → top-K records (frames + transcripts mixed)
    │          re-sorted by timestamp (chronological order)
    │
    ├─► frame records      → load JPEG bytes from disk
    └─► transcript records → caption text → prompt
    │
    ▼
[llava:7b] ── transcript context + frame images + question → answer
```

### Key Design Decisions

- **One collection, two record types**: frames and transcript chunks share a ChromaDB collection with a `record_type` field. Semantic search retrieves whichever is most relevant to the question; the query orchestrator routes them to the right part of the prompt.
- **Re-sort by timestamp**: similarity search ranks by relevance; we then re-sort results chronologically so the model receives content in the order it appeared in the video.
- **Descriptions are for retrieval only**: the final answer always uses real JPEG images, not stored text descriptions. Description quality affects recall; vision model quality affects answer quality.
- **Best-effort transcripts**: caption download never aborts ingest. Videos without English captions are indexed as frames-only.
- **Backward compatibility**: `meta.get("record_type", "frame")` throughout — old records without the field are treated as frames.

---

## 4. Tech Stack & Rationale

| Package | Version | Role | Why |
|---------|---------|------|-----|
| `yt-dlp` | 2026.3.17+ | Download video + captions | Industry standard; handles format selection and VTT download |
| `opencv-python-headless` | 4.13.0+ | Frame extraction | Headless — no GUI deps, deploys cleanly |
| `ollama` | 0.6.0+ | SDK for local AI models | Module-level functions, no client object to thread through |
| `llava:7b` | via Ollama | Vision: describe frames + answer questions | Free, local, capable vision-language model |
| `nomic-embed-text` | via Ollama | Embeddings: 768-dim vectors | Fast, high-quality local embedding model |
| `chromadb` | 0.6.3+ | Vector database | In-memory or persistent, zero-config, no server |
| `streamlit` | 1.45.0+ | Web UI | Fastest path from Python to a shareable web app |
| `Pillow` | 10.0.0+ | Image display in Streamlit | Render retrieved frames |

**Python**: 3.12
**Package manager**: `uv` (local dev) / `pip` + `requirements.txt` (deployment)

---

## 5. Directory Structure

```
video-rag/
│
├── app.py                    # Streamlit entry point
│
├── src/
│   ├── __init__.py
│   ├── config.py             # All settings — env-overridable constants
│   ├── ingest.py             # Full ingestion pipeline
│   ├── query.py              # Full query pipeline
│   └── utils.py              # Timestamp, ID builders, URL parsing
│
├── tests/
│   ├── __init__.py
│   ├── test_config.py        # 7 tests
│   ├── test_ingest.py        # 42 tests
│   ├── test_query.py         # 23 tests
│   └── test_utils.py         # 15 tests
│
├── scripts/
│   └── smoke_test.py         # End-to-end test (not pytest) — run directly
│
├── requirements.txt          # Pinned deps
├── packages.txt              # System packages (ffmpeg)
└── PROJECT_PLAN.md           # This file
```

### What Lives Where

| Concern | File |
|---------|------|
| Model names, frame interval, chunk size, paths | `src/config.py` |
| Download, extract frames, download captions, parse VTT, describe, embed, store | `src/ingest.py` |
| Embed question, semantic search, load images, build prompt, generate answer | `src/query.py` |
| Timestamp formatting, frame/transcript ID builders, video ID extraction | `src/utils.py` |
| UI layout, session state, progress, chat interface | `app.py` |

---

## 6. Implementation Phases

### Phase 1 — Scaffolding & Config ✓

**Deliverable**: `src/config.py` with all settings as typed constants, env-overridable.

```python
VISION_MODEL = "llava:7b"
EMBED_MODEL  = "nomic-embed-text"
EMBED_DIM    = 768
FRAME_INTERVAL_SECONDS   = 30
TRANSCRIPT_CHUNK_SECONDS = 30
JPEG_QUALITY  = 85
VIDEO_FORMAT  = "bestvideo[height<=720][ext=mp4]/best[height<=720]"
COLLECTION_NAME  = "video_frames"
TOP_K_RESULTS    = 6
```

---

### Phase 2 — Ingestion Pipeline ✓

**Deliverable**: `src/ingest.py` — given a YouTube URL, produces a populated ChromaDB collection.

Key functions:

| Function | What it does |
|----------|-------------|
| `download_video(url, dir)` | yt-dlp → 720p MP4, returns `(Path, video_id)` |
| `extract_frames(video_path, video_id, dir)` | OpenCV → one JPEG every N seconds |
| `download_transcript(url, video_id, dir)` | yt-dlp → `.en.vtt`, best-effort (returns None if unavailable) |
| `_parse_vtt(vtt_path, ...)` | Strip inline tags, deduplicate sliding-window lines, chunk into N-second windows |
| `describe_frame(frame_path)` | `ollama.chat(llava:7b, images=[bytes])` → text description |
| `embed_text(text)` | `ollama.embeddings(nomic-embed-text)` → `list[float]` (768-dim) |
| `is_video_indexed(collection, video_id)` | Guard — returns True if already ingested |
| `ingest(url, work_dir, collection, progress_callback)` | Orchestrator — runs all stages, idempotent |

ChromaDB records:

```python
# Frame record
{
  "record_type": "frame",
  "video_id": str, "video_url": str,
  "frame_index": int, "sequence_number": int,
  "timestamp": float, "timestamp_str": str,
  "frame_path": str,        # absolute path to JPEG
}

# Transcript record
{
  "record_type": "transcript",
  "video_id": str, "video_url": str,
  "sequence_number": int, "frame_index": -1,
  "timestamp": float, "timestamp_str": str,
  "frame_path": "",         # empty — no image
}
```

IDs: `{video_id}_frame_{frame_index:06d}` and `{video_id}_transcript_{start_seconds:06d}` — the `_frame_` vs `_transcript_` infix prevents collisions.

---

### Phase 3 — Query Pipeline ✓

**Deliverable**: `src/query.py` — given a question and collection, returns a cited answer.

Key functions:

| Function | What it does |
|----------|-------------|
| `embed_question(question)` | `ollama.embeddings(nomic-embed-text, prompt=question)` |
| `search_frames(collection, vector, k)` | ChromaDB cosine search → re-sorted by timestamp |
| `load_frame_images(frame_results)` | Read JPEG bytes; skip transcripts; skip missing files silently |
| `answer_question(question, frames_with_images, transcript_results)` | Build prompt (transcript text + frame images) → `ollama.chat(llava:7b)` |
| `query(collection, question, k)` | Orchestrator — embed → search → split by type → load images → answer |

`query()` splits results by `record_type`:
- `record_type="frame"` → `load_frame_images()` → sent as images to llava
- `record_type="transcript"` → caption text → sent as text context to llava

Fallback: if both images AND transcripts are empty (e.g. Streamlit Cloud container reset), return a clear "No content" message without calling the model.

---

### Phase 4 — Streamlit UI ✓

**Deliverable**: `app.py` — full working web app.

**Layout**:

```
┌─────────────────────────────────────────────────────────────┐
│ SIDEBAR                   │ MAIN AREA                        │
│ ──────────────────────    │ ──────────────────────────────── │
│ 🎬 Video RAG              │  Video RAG                       │
│ Locally powered by Ollama │                                  │
│                           │  [youtube.com/watch?v=...] [Analyze]│
│ Ollama ✓  Ready           │                                  │
│                           │  ── st.status (during ingest) ── │
│ Sources per answer: [6]   │  Downloading...                  │
│                           │  ████████░░ 8/10 frames          │
│ [🗑 Clear session]        │  ✓ 10 frames · 12 transcript chunks│
│                           │                                  │
│ Indexed                   │  ── Chat interface ──            │
│ youtube.com/...           │  👤 What is the main topic?      │
│ · 10 frames               │  🤖 This video covers...         │
│ · 12 transcript chunks    │     [Sources ▼]                  │
│                           │                                  │
│                           │  👤 What was said at 01:30?      │
│                           │  🤖 At 01:30, the speaker...     │
│                           │     [Sources ▼]                  │
│                           │                                  │
│                           │  ┌─ Ask a question... ──────────┐│
└───────────────────────────┴─────────────────────────────────┘
```

**Session state**:

```python
st.session_state.collection      # chromadb.EphemeralClient collection
st.session_state.work_dir        # Path(tempfile.mkdtemp())
st.session_state.ingested_url    # str | None — one video per session
st.session_state.frame_count     # int
st.session_state.transcript_count# int
st.session_state.chat_history    # list[{question, answer, sources}]
```

**UX rules**:
- Analyze button disabled while Ollama is offline (live check on every page load)
- Same URL → "already indexed" message; different URL → "clear session first" message
- Sources expander per answer: frame thumbnails with clickable `[MM:SS]` YouTube deep-links; transcript chunks as blockquotes with jump-to links
- Top-K slider in sidebar wired to `query(k=top_k)` at runtime

---

### Phase 5 — Testing ✓

**87 tests, all passing.** Ollama not required to run tests — all AI calls are mocked.

| File | Tests | What's covered |
|------|-------|----------------|
| `test_config.py` | 7 | Defaults, env overrides |
| `test_utils.py` | 15 | Timestamp format, video ID extraction, ID builders |
| `test_ingest.py` | 42 | VTT parsing, frame extraction, describe/embed (mocked), orchestrator, transcript records |
| `test_query.py` | 23 | Embed question, search, image loading, answer building, transcript routing, orchestrator |

Run with:
```bash
pytest tests/
```

---

### Phase 6 — Deployment

**Note**: Ollama requires a machine with sufficient RAM to run the models (~8GB for llava:7b). Streamlit Community Cloud does not provide this — it is suited for CPU-only Python apps.

**Deployment options**:

| Option | Effort | Cost | Notes |
|--------|--------|------|-------|
| Local (`streamlit run app.py`) | None | Free | Best for demos — full capability |
| Self-hosted VPS (e.g. Hetzner CX31) | Medium | ~€10/mo | Install Ollama + Streamlit, expose port |
| Docker Compose (Ollama + Streamlit) | Medium | Infrastructure cost | Portable, reproducible |
| Swap to cloud API (Gemini/OpenAI) | High | API costs | Would require replacing `src/ingest.py` and `src/query.py` calls |

**For a portfolio demo**: run locally and record a screen capture / GIF for the README. The smoke test output (`smoke_test_output/`) provides sample frames and answers to showcase.

---

## 7. Streamlit Cloud Deployment SOP

> Only applicable if you replace Ollama with a cloud AI API. The steps below assume that swap has been made.

### Pre-deployment Checklist

- [ ] `requirements.txt` exists with all dependencies pinned
- [ ] `packages.txt` contains `ffmpeg`
- [ ] `app.py` at repo root
- [ ] `chromadb.EphemeralClient()` used (Streamlit Cloud filesystem is ephemeral)
- [ ] Frame/video dirs use `tempfile.mkdtemp()`
- [ ] API key added to Streamlit Cloud secrets, not hardcoded

### Deployment Steps

1. Push repo to GitHub (public)
2. Go to **share.streamlit.io** → New app
3. Select your repo, branch `main`, file `app.py`
4. Add secrets in Advanced Settings
5. Click Deploy — first deploy takes ~3 min (installs ffmpeg + deps)

---

## 8. GitHub Portfolio Setup

### README should contain

- What it does (1 paragraph)
- Architecture diagram
- Live demo link or demo GIF
- Tech stack badges
- How to run locally (5 commands max)
- Tuning knobs table

### Suggested badges

```markdown
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-red)
![Ollama](https://img.shields.io/badge/Ollama-local-black)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.6.3-green)
```

---

## 9. Tuning Knobs

| Setting | Default | Lower → | Higher → |
|---------|---------|---------|---------|
| `FRAME_INTERVAL_SECONDS` | 30 | More frames, slower ingest, better visual coverage | Fewer frames, faster ingest |
| `TRANSCRIPT_CHUNK_SECONDS` | 30 | Finer-grained caption chunks | Larger chunks, more context per record |
| `TOP_K_RESULTS` | 6 | Fewer sources, smaller prompt, faster | More context, potentially better answers |
| `JPEG_QUALITY` | 85 | Smaller files | Higher visual detail for llava |
| `VISION_MODEL` | `llava:7b` | — | `llava:13b` for better accuracy (slower) |

---

## 10. Common Errors & Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `Cannot reach Ollama` | Ollama not running | Run `ollama serve` in a terminal |
| `Missing models: llava:7b` | Model not pulled | `ollama pull llava:7b` |
| `Could not open video` | yt-dlp downloaded webm, ffmpeg missing | Install ffmpeg: `brew install ffmpeg` |
| `dimension mismatch` in ChromaDB | EMBED_DIM doesn't match model | Ensure `EMBED_DIM=768` matches `nomic-embed-text` output |
| `CHROMA_TELEMETRY` noise in logs | `import chromadb` before env var | Set `os.environ["CHROMA_TELEMETRY"] = "false"` before importing chromadb |
| Frame thumbnails missing in UI | Session reset cleared temp dir | Re-ingest — use Clear session then Analyze again |
| No transcript chunks indexed | Video has no English auto-captions | Expected — pipeline indexes frames only |
| Streamlit session resets | New browser tab or server restart | Expected — re-ingest the video |

---

## Build Order Summary

```
Phase 1 (Config)     ✓
    → Phase 2 (Ingest)      ✓
        → Phase 3 (Query)       ✓
            → Phase 4 (UI)          ✓
                → Phase 5 (Tests)       ✓  87/87 passing
                    → Phase 6 (Deploy)      — see deployment options above
```

---

*Last updated: 2026-05-22*
