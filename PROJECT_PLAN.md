# Video RAG — Project Plan & SOP

> **Goal**: Build a production-grade Video RAG system that takes a YouTube URL, visually understands the video frame by frame using Gemini's vision model, indexes frame descriptions in ChromaDB, and exposes an interactive Q&A interface deployed live on Streamlit Cloud.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Why Visual RAG vs Transcript RAG](#2-why-visual-rag-vs-transcript-rag)
3. [System Architecture](#3-system-architecture)
4. [Tech Stack & Rationale](#4-tech-stack--rationale)
5. [Directory Structure](#5-directory-structure)
6. [Implementation Phases](#6-implementation-phases)
   - [Phase 1 — Scaffolding & Config](#phase-1--scaffolding--config)
   - [Phase 2 — Ingestion Pipeline](#phase-2--ingestion-pipeline)
   - [Phase 3 — Query Pipeline](#phase-3--query-pipeline)
   - [Phase 4 — Streamlit UI](#phase-4--streamlit-ui)
   - [Phase 5 — Testing](#phase-5--testing)
   - [Phase 6 — Deployment](#phase-6--deployment)
7. [API & Rate Limit Budget](#7-api--rate-limit-budget)
8. [Streamlit Cloud Deployment SOP](#8-streamlit-cloud-deployment-sop)
9. [GitHub Portfolio Setup](#9-github-portfolio-setup)
10. [Tuning Knobs](#10-tuning-knobs)
11. [Common Errors & Fixes](#11-common-errors--fixes)

---

## 1. Project Overview

### What It Does

| Input | Process | Output |
|-------|---------|--------|
| YouTube URL | Download → Extract frames → AI describes each frame → Embed descriptions → Store in vector DB | Searchable visual index |
| User question | Embed question → Semantic search → Load top-K frames → AI looks at real images | Grounded visual answer |

### Key Properties
- **Visual, not textual**: answers are grounded in what the AI *sees*, not what was *said*
- **Zero-cost on free tier**: Gemini 2.5 Flash (15 RPM / 1500 RPD) + ChromaDB local
- **One-command run**: `streamlit run app.py`
- **Shareable**: deploys to Streamlit Cloud with a public URL

---

## 2. Why Visual RAG vs Transcript RAG

| Capability | Transcript RAG | Visual RAG (this project) |
|-----------|---------------|--------------------------|
| "What was on the whiteboard?" | Cannot answer | Reads text from frame |
| "What libraries were imported?" | Cannot answer | Reads code from screen |
| "Describe the diagram shown" | Cannot answer | Describes the diagram |
| "What did the speaker say?" | Works well | Works (from description) |

Transcript RAG is blind to anything visual. This system is not.

---

## 3. System Architecture

### Ingestion Pipeline *(runs once per video)*

```
YouTube URL
    │
    ▼
[yt-dlp] ──────────── download 720p MP4
    │
    ▼
[OpenCV] ──────────── extract 1 JPEG frame every N seconds
    │
    ▼
[Gemini 2.5 Flash] ── describe each frame → rich text (vision call)
    │
    ▼
[gemini-embedding-001] embed description → 3072-dim float vector
    │
    ▼
[ChromaDB] ─────────── store: vector + description + timestamp + frame path
```

### Query Pipeline *(runs on every question)*

```
User Question
    │
    ▼
[gemini-embedding-001] embed question → 3072-dim vector (RETRIEVAL_QUERY mode)
    │
    ▼
[ChromaDB] ─────────── semantic search → top-K most relevant frame records
    │
    ▼
[Disk] ─────────────── load actual JPEG files from stored paths
    │
    ▼
[Gemini 2.5 Flash] ── look at real images + question → grounded answer
    │
    ▼
Answer (with frame timestamps cited)
```

### Key Design Insight
> Descriptions are only for *retrieval*. The final answer always uses the *real images*. This means the answer quality is bounded by vision capability, not by the description quality.

---

## 4. Tech Stack & Rationale

| Package | Version | Role | Why This Choice |
|---------|---------|------|----------------|
| `yt-dlp` | 2026.3.17+ | YouTube downloader | Industry standard, handles format merging automatically |
| `opencv-python-headless` | 4.13.0+ | Frame extraction | Headless variant — no GUI deps, deploys cleanly on servers |
| `google-genai` | 1.74.0+ | Gemini SDK | New unified SDK handling both vision generation and embedding |
| `chromadb` | 0.6.3+ | Vector database | Local, zero-config, in-memory or persistent, no server needed |
| `streamlit` | latest | Web UI | Fastest path from Python to a shareable web app |
| `python-dotenv` | latest | Secrets management | Keeps API key out of source code |
| `Pillow` | latest | Image display in Streamlit | Render retrieved frames in the UI |

**Python**: 3.12  
**Package manager**: `uv` (local dev) / `pip` + `requirements.txt` (Streamlit Cloud)

---

## 5. Directory Structure

```
video-rag/
│
├── app.py                    # Streamlit entry point — the only file Streamlit runs
│
├── src/                      # All core logic lives here — importable package
│   ├── __init__.py
│   ├── config.py             # Centralized settings (env vars, model names, paths)
│   ├── ingest.py             # Ingestion pipeline (download → extract → describe → index)
│   ├── query.py              # Query pipeline (embed → search → load → answer)
│   └── utils.py              # Shared helpers (timestamp formatting, path utils)
│
├── tests/
│   ├── __init__.py
│   ├── test_config.py
│   ├── test_ingest.py
│   └── test_query.py
│
├── .env                      # Local secrets — NEVER commit
├── .env.example              # Template committed to git
├── .gitignore
├── requirements.txt          # Pinned deps for Streamlit Cloud
├── packages.txt              # System packages for Streamlit Cloud (ffmpeg)
├── README.md
└── PROJECT_PLAN.md           # This file
```

### What Lives Where

| Concern | File |
|---------|------|
| API key, model names, frame interval, paths | `src/config.py` |
| Download video, extract frames, describe frames, embed, store in ChromaDB | `src/ingest.py` |
| Embed question, semantic search, load images, generate answer | `src/query.py` |
| Timestamp formatting, path helpers | `src/utils.py` |
| UI layout, session state, Streamlit widgets | `app.py` |

---

## 6. Implementation Phases

### Phase 1 — Scaffolding & Config

**Goal**: Empty repo → installable project with all config wired up.

**Steps**:
1. Initialize git repo
2. Create `pyproject.toml` / `requirements.txt`
3. Create `.env.example` and `.gitignore`
4. Write `src/config.py` — all settings as typed constants loaded from environment
5. Verify: `python -c "from src.config import settings; print(settings)"` succeeds

**Deliverable**: `src/config.py` with all knobs in one place

**Config values to define**:
```python
GEMINI_API_KEY       # from env
VISION_MODEL         # "gemini-2.5-flash"
EMBED_MODEL          # "gemini-embedding-001"  
EMBED_DIM            # 3072
FRAME_INTERVAL_SECS  # 30 (tunable)
JPEG_QUALITY         # 85
VIDEO_FORMAT         # yt-dlp format string (720p MP4)
COLLECTION_NAME      # "video_frames"
TOP_K_RESULTS        # 3
FRAMES_DIR           # Path to frame storage
VIDEOS_DIR           # Path to video storage
```

---

### Phase 2 — Ingestion Pipeline

**Goal**: Given a YouTube URL, produce a populated ChromaDB collection.

**Steps**:
1. Write `src/utils.py` → `format_timestamp(seconds) -> str`
2. Write `src/ingest.py`:
   - `download_video(url) -> Path`
   - `extract_frames(video_path) -> list[FrameRecord]`
   - `describe_frame(client, frame_path) -> str`
   - `embed_text(client, text, task_type) -> list[float]`
   - `ingest(url) -> tuple[genai.Client, chromadb.Collection]`
3. Manual test: run ingest on a short YouTube video (~2 min), verify frames folder populated and ChromaDB has records

**FrameRecord** (TypedDict or dataclass):
```python
{
    "frame_index": int,
    "timestamp": float,       # seconds from video start
    "timestamp_str": str,     # "MM:SS" display format
    "path": Path,             # absolute path to JPEG
}
```

**Rate limit guard**: `time.sleep(2)` between frames (2 calls per frame × 15 RPM = safe)

---

### Phase 3 — Query Pipeline

**Goal**: Given a question + existing collection, return a cited answer.

**Steps**:
1. Write `src/query.py`:
   - `embed_question(client, question) -> list[float]` — uses `RETRIEVAL_QUERY` task type
   - `search_frames(collection, question_vector, k) -> list[FrameResult]`
   - `answer_question(client, question, frame_paths) -> str`
   - `query(client, collection, question) -> QueryResult`
2. Manual test: query the collection built in Phase 2, verify answers are grounded in visuals

**FrameResult**:
```python
{
    "frame_path": str,
    "timestamp_str": str,
    "description": str,    # the stored text description
    "distance": float,     # ChromaDB similarity score
}
```

**QueryResult**:
```python
{
    "answer": str,
    "sources": list[FrameResult],   # top-K frames used
}
```

---

### Phase 4 — Streamlit UI

**Goal**: Full working web app with clean UX.

**UI Layout**:

```
┌─────────────────────────────────────────────────────────────┐
│ SIDEBAR                    │ MAIN AREA                       │
│ ─────────────────          │ ─────────────────────────────── │
│ [API Key input]            │  Video RAG — AI That Sees YouTube│
│ (hidden if in secrets)     │                                 │
│                            │  [YouTube URL input]            │
│ Frame Interval: [30]s      │  [Analyze Video] button         │
│ Top-K Results:  [3]        │                                 │
│                            │  ── Progress (during ingest) ── │
│ [Clear session]            │  ✓ Downloading...               │
│                            │  ✓ Extracting 20 frames...      │
│                            │  ✓ [12/20] Describing frames... │
│                            │  ✓ Indexed into ChromaDB        │
│                            │                                 │
│                            │  ── Q&A Interface ──            │
│                            │  [Question input + Send]        │
│                            │                                 │
│                            │  AI Answer:                     │
│                            │  "At 01:30, the whiteboard..."  │
│                            │                                 │
│                            │  Supporting frames:             │
│                            │  [IMG t=01:30] [IMG t=02:00]   │
└─────────────────────────────────────────────────────────────┘
```

**Streamlit Session State keys**:
```python
st.session_state["genai_client"]    # genai.Client — reused across questions
st.session_state["collection"]      # chromadb.Collection — in-memory per session
st.session_state["video_url"]       # last ingested URL (skip re-ingest if same URL)
st.session_state["chat_history"]    # list of (question, QueryResult) tuples
st.session_state["ingested"]        # bool — ingestion complete flag
```

**Streamlit-specific concerns**:
- API key: read from `st.secrets["GEMINI_API_KEY"]` first, fall back to sidebar input
- File storage: use `tempfile.mkdtemp()` so files survive within the session
- ChromaDB: use `chromadb.EphemeralClient()` — in-memory, no disk persistence needed on cloud
- Re-ingest guard: check `st.session_state["video_url"] == url` before triggering ingest
- Progress: use `st.progress()` + `st.status()` during frame processing

---

### Phase 5 — Testing

**Goal**: Confidence that each component works in isolation.

**Tests to write**:

| Test file | What it tests |
|-----------|--------------|
| `tests/test_config.py` | Settings load correctly, missing key raises immediately |
| `tests/test_ingest.py` | `format_timestamp`, `extract_frames` (mock video), ChromaDB add |
| `tests/test_query.py` | `embed_question` task type, `search_frames` returns correct shape |

**Testing approach**:
- Mock Gemini API calls (no real API calls in tests)
- Use a tiny synthetic video or pre-extracted frames for `extract_frames` test
- Test ChromaDB operations with an ephemeral in-process client

---

### Phase 6 — Deployment

**Goal**: Live public URL on Streamlit Cloud.

**Steps**:
1. Push repo to GitHub (public repo for portfolio)
2. Add `requirements.txt` with all pinned versions
3. Add `packages.txt` with `ffmpeg` (needed by yt-dlp for video merging)
4. Go to share.streamlit.io → New app → point to `app.py`
5. Add `GEMINI_API_KEY` in Streamlit Cloud secrets (Settings → Secrets)
6. Verify end-to-end with a test video

---

## 7. API & Rate Limit Budget

### Free Tier Limits (Gemini API)

| Model | Limit | Our usage |
|-------|-------|-----------|
| Gemini 2.5 Flash | 15 RPM / 1500 RPD | 1 call/frame (describe) + 1 call/question (answer) |
| gemini-embedding-001 | 10M tokens/min | 1 call/frame (index) + 1 call/question (search) |

### Math for a 10-minute video at 30s intervals

```
Frames = 600s ÷ 30s = 20 frames

Ingestion:
  - 20 × describe_frame calls   (Gemini Flash vision)
  - 20 × embed_text calls       (embedding)
  - Total: 40 API calls

With 2s sleep between frames:
  - Wall time ≈ 20 × (describe + embed + 2s sleep) ≈ 3-4 minutes
  - Peak rate ≈ 2 calls per 2s = 1 RPM per call type — well under 15 RPM limit

Per question:
  - 1 embed call
  - 1 vision call (with 3 images)
  - Total: 2 API calls per question
```

### Cost: $0 on free tier for learning/demo purposes.

---

## 8. Streamlit Cloud Deployment SOP

### Pre-deployment Checklist

- [ ] `requirements.txt` exists with all dependencies pinned
- [ ] `packages.txt` contains `ffmpeg`
- [ ] `.env` is in `.gitignore`
- [ ] `.env.example` committed with placeholder values
- [ ] `app.py` at repo root (or configured entry point)
- [ ] API key added to Streamlit Cloud secrets, NOT hardcoded
- [ ] `chromadb.EphemeralClient()` used (not `PersistentClient`) — Streamlit Cloud filesystem is ephemeral
- [ ] Frame/video dirs use `tempfile.mkdtemp()` rather than hardcoded paths

### Streamlit Secrets Format

In Streamlit Cloud Settings → Secrets:
```toml
GEMINI_API_KEY = "your_api_key_here"
```

In `src/config.py`, read with:
```python
import streamlit as st
key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
```

### Deployment Steps

1. **GitHub**: Push to `main` branch of a public repo
2. **Streamlit Cloud**: `share.streamlit.io` → New app
3. **Repository**: Select your repo, branch `main`, file `app.py`
4. **Secrets**: Paste the TOML block above in Advanced Settings → Secrets
5. **Deploy**: Click Deploy. First deploy takes ~3 min (installs ffmpeg + Python deps)
6. **Test**: Paste a short YouTube URL, click Analyze, ask a question

---

## 9. GitHub Portfolio Setup

### Repository Structure for Portfolio Appeal

```
README.md should contain:
  - What it does (1 paragraph)
  - Architecture diagram (mermaid or image)
  - Live demo link (Streamlit Cloud URL)
  - Tech stack badges
  - How to run locally (5 commands max)
  - How to deploy your own copy
```

### Suggested README badges
```markdown
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-deployed-red)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.6.3-green)
```

### Local Run (README quickstart)
```bash
git clone <your-repo>
cd video-rag
cp .env.example .env        # add your GEMINI_API_KEY
pip install -r requirements.txt
streamlit run app.py
```

---

## 10. Tuning Knobs

| Setting | Default | Lower = | Higher = |
|---------|---------|---------|---------|
| `FRAME_INTERVAL_SECS` | 30 | More frames, more API calls, slower ingest, better coverage | Fewer frames, faster ingest, may miss moments |
| `TOP_K_RESULTS` | 3 | Fewer images sent to VLM, smaller prompt, faster | More context, better answers, larger prompt |
| `JPEG_QUALITY` | 85 | Smaller files, faster uploads to Gemini | Higher quality, Gemini sees more detail |
| `VIDEO_FORMAT` | 720p | Lower res = smaller file | Higher res = more detail but larger download |

---

## 11. Common Errors & Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `KeyError: GEMINI_API_KEY` | `.env` not loaded or key missing | Check `.env` file exists and `load_dotenv()` called before `os.environ[]` |
| `CHROMA_TELEMETRY` noise in logs | `import chromadb` before setting env var | Set `os.environ["CHROMA_TELEMETRY"] = "false"` **before** `import chromadb` |
| `ResourceExhausted: 429` | Hit Gemini rate limit | Increase sleep between frames or reduce `FRAME_INTERVAL_SECS` |
| `Could not open video` | yt-dlp downloaded webm not mp4 | Check `VIDEO_FORMAT` string; add `ffmpeg` to `packages.txt` |
| `dimension mismatch` in ChromaDB | EMBED_DIM doesn't match model output | Ensure `EMBED_DIM = 3072` for `gemini-embedding-001` |
| Streamlit session resets on redeploy | New deployment clears in-memory state | Expected behavior — user must re-ingest. No fix needed for demo. |
| `noplaylist` skips single video | URL is a playlist URL, not single video | Use single video URLs, not playlist/channel URLs |

---

## Build Order Summary

```
Phase 1 (Config)
    → Phase 2 (Ingest)
        → Phase 3 (Query)
            → Phase 4 (Streamlit UI)
                → Phase 5 (Tests)
                    → Phase 6 (Deploy)
```

Each phase has a clear deliverable. We do not move to the next phase until the current one works end-to-end.

---

*Last updated: 2026-05-22*
