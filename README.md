# Video RAG — AI That Actually Sees YouTube

A production-grade Visual RAG system that takes a YouTube URL, watches the video frame by frame, has Gemini 2.5 Flash describe what it sees in each frame, stores those descriptions in a ChromaDB vector database, and answers questions grounded in what the AI literally sees.

## Live Demo

> Deploy link will appear here after Streamlit Cloud deployment.

## Why Visual RAG?

Most YouTube AI projects extract the *transcript* — what was *said*. That completely misses:
- Code shown on screen
- Whiteboard equations
- Diagrams and charts
- Terminal output

This system retrieves **actual video frames** and uses vision AI to answer based on what it sees.

## Architecture

```
YouTube URL → yt-dlp → OpenCV frames → Gemini 2.5 Flash (describe) → embed → ChromaDB
User question → embed → ChromaDB search → load frames → Gemini 2.5 Flash (visual Q&A) → Answer
```

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-deployed-red)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.6.3-green)

| Component | Role |
|-----------|------|
| `yt-dlp` | Download YouTube video as 720p MP4 |
| `opencv-python-headless` | Extract one JPEG frame every N seconds |
| `google-genai` (Gemini 2.5 Flash) | Describe each frame + answer questions with vision |
| `google-genai` (gemini-embedding-001) | 3072-dim semantic embeddings |
| `chromadb` | Local vector database — no server needed |
| `streamlit` | Web UI with live progress and chat interface |

## Quickstart (Local)

```bash
git clone <this-repo>
cd video-rag

# 1. Create and activate virtual environment
uv venv --python 3.12
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
uv pip install -e ".[dev]"

# 3. Add your Gemini API key
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here
# Get a free key at https://aistudio.google.com

# 4. Run the app
streamlit run app.py
```

## Get Your Free Gemini API Key

1. Go to **https://aistudio.google.com**
2. Sign in with your Google account
3. Click **"Get API key"** in the sidebar
4. Click **"Create API key in new project"**
5. Copy and paste into your `.env` file

No credit card required. Free tier: 15 requests/min, 1500 requests/day.

## Deploy to Streamlit Cloud

1. Push this repo to GitHub (public)
2. Go to **share.streamlit.io** → New app
3. Select your repo, branch `main`, file `app.py`
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
5. Click Deploy

## Project Structure

```
video-rag/
├── app.py              # Streamlit UI entry point
├── src/
│   ├── config.py       # All settings in one place
│   ├── ingest.py       # Download → extract → describe → index
│   ├── query.py        # Embed → search → visual answer
│   └── utils.py        # Shared helpers
├── tests/
├── requirements.txt    # Pinned deps for Streamlit Cloud
└── packages.txt        # System deps (ffmpeg) for Streamlit Cloud
```
