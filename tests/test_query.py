"""
Tests for src/query.py.

All Ollama calls are mocked. ChromaDB uses EphemeralClient.
"""

import os
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

os.environ["CHROMA_TELEMETRY"] = "false"
import chromadb

from src.query import (
    FrameResult,
    QueryResult,
    embed_question,
    search_frames,
    load_frame_images,
    answer_question,
    query,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_collection() -> chromadb.Collection:
    client = chromadb.EphemeralClient()
    return client.get_or_create_collection(
        name=f"test_query_{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"},
    )


def make_frame_result(
    timestamp: float = 0.0,
    frame_path: str = "/fake/frame.jpg",
    record_type: str = "frame",
) -> FrameResult:
    return FrameResult(
        frame_id=f"vid_frame_{int(timestamp):06d}",
        record_type=record_type,
        video_id="vid",
        video_url="https://youtube.com/watch?v=vid",
        sequence_number=0,
        frame_index=int(timestamp),
        timestamp=timestamp,
        timestamp_str="00:00",
        frame_path=frame_path,
        description="A frame description.",
        similarity_score=0.95,
    )


def seed_collection(collection: chromadb.Collection, n: int = 2) -> list[dict]:
    """Add n frame records and return their metadata dicts."""
    records = []
    for i in range(n):
        meta = {
            "record_type": "frame",
            "video_id": "vid",
            "video_url": "https://youtube.com/watch?v=vid",
            "sequence_number": i,
            "frame_index": i * 900,
            "timestamp": float(i * 30),
            "timestamp_str": f"00:{i*30:02d}",
            "frame_path": f"/fake/vid_frame_{i*900:06d}.jpg",
        }
        collection.add(
            ids=[f"vid_frame_{i*900:06d}"],
            embeddings=[[float(i) * 0.01] * 768],
            documents=[f"Description of frame {i}"],
            metadatas=[meta],
        )
        records.append(meta)
    return records


def seed_transcript(collection: chromadb.Collection, n: int = 1) -> list[dict]:
    """Add n transcript records and return their metadata dicts."""
    records = []
    for i in range(n):
        meta = {
            "record_type": "transcript",
            "video_id": "vid",
            "video_url": "https://youtube.com/watch?v=vid",
            "sequence_number": i,
            "frame_index": -1,
            "timestamp": float(i * 30),
            "timestamp_str": f"00:{i*30:02d}",
            "frame_path": "",
        }
        collection.add(
            ids=[f"vid_transcript_{i*30:06d}"],
            embeddings=[[float(i) * 0.01] * 768],
            documents=[f"Spoken words at chunk {i}"],
            metadatas=[meta],
        )
        records.append(meta)
    return records


# ---------------------------------------------------------------------------
# embed_question
# ---------------------------------------------------------------------------

class TestEmbedQuestion:
    def test_returns_list_of_768_floats(self):
        mock_response = MagicMock()
        mock_response.embedding = [0.1] * 768

        with patch("ollama.embeddings", return_value=mock_response):
            result = embed_question("What is on the whiteboard?")

        assert isinstance(result, list) and len(result) == 768

    def test_passes_question_text_to_api(self):
        mock_response = MagicMock()
        mock_response.embedding = [0.0] * 768

        with patch("ollama.embeddings", return_value=mock_response) as mock_embed:
            embed_question("my specific question")

        assert mock_embed.call_args.kwargs["prompt"] == "my specific question"

    def test_uses_correct_embed_model(self):
        from src import config

        mock_response = MagicMock()
        mock_response.embedding = [0.0] * 768

        with patch("ollama.embeddings", return_value=mock_response) as mock_embed:
            embed_question("question")

        assert mock_embed.call_args.kwargs["model"] == config.EMBED_MODEL


# ---------------------------------------------------------------------------
# search_frames
# ---------------------------------------------------------------------------

class TestSearchFrames:
    def test_returns_results(self):
        collection = make_collection()
        seed_collection(collection, n=2)
        results = search_frames(collection, [0.0] * 768, k=2)
        assert len(results) == 2

    def test_results_are_sorted_by_timestamp(self):
        collection = make_collection()
        seed_collection(collection, n=3)
        results = search_frames(collection, [0.0] * 768, k=3)
        timestamps = [r["timestamp"] for r in results]
        assert timestamps == sorted(timestamps)

    def test_similarity_score_is_between_0_and_1(self):
        collection = make_collection()
        seed_collection(collection, n=1)
        results = search_frames(collection, [0.0] * 768, k=1)
        assert 0.0 <= results[0]["similarity_score"] <= 1.0

    def test_record_type_populated(self):
        collection = make_collection()
        seed_collection(collection, n=1)
        results = search_frames(collection, [0.0] * 768, k=1)
        assert results[0]["record_type"] == "frame"

    def test_transcript_record_type_populated(self):
        collection = make_collection()
        seed_transcript(collection, n=1)
        results = search_frames(collection, [0.0] * 768, k=1)
        assert results[0]["record_type"] == "transcript"

    def test_respects_k_parameter(self):
        collection = make_collection()
        seed_collection(collection, n=3)
        results = search_frames(collection, [0.0] * 768, k=2)
        assert len(results) == 2


# ---------------------------------------------------------------------------
# load_frame_images
# ---------------------------------------------------------------------------

class TestLoadFrameImages:
    def test_loads_existing_file(self, tmp_path):
        frame_file = tmp_path / "frame.jpg"
        frame_file.write_bytes(b"fake_jpeg_data")
        result = make_frame_result(frame_path=str(frame_file))
        loaded = load_frame_images([result])
        assert len(loaded) == 1
        assert loaded[0][1] == b"fake_jpeg_data"

    def test_skips_missing_file_gracefully(self):
        result = make_frame_result(frame_path="/does/not/exist.jpg")
        assert load_frame_images([result]) == []

    def test_skips_transcript_records(self, tmp_path):
        # Even if a transcript record has a path, it should be skipped
        frame_file = tmp_path / "frame.jpg"
        frame_file.write_bytes(b"data")
        transcript = make_frame_result(
            frame_path=str(frame_file), record_type="transcript"
        )
        assert load_frame_images([transcript]) == []

    def test_loads_frames_but_skips_transcripts(self, tmp_path):
        frame_file = tmp_path / "frame.jpg"
        frame_file.write_bytes(b"jpeg")
        frame = make_frame_result(frame_path=str(frame_file), record_type="frame")
        transcript = make_frame_result(frame_path="", record_type="transcript")

        loaded = load_frame_images([frame, transcript])
        assert len(loaded) == 1
        assert loaded[0][0]["record_type"] == "frame"

    def test_preserves_order_of_existing_files(self, tmp_path):
        results = []
        for i in range(3):
            p = tmp_path / f"frame_{i}.jpg"
            p.write_bytes(f"jpeg_{i}".encode())
            results.append(make_frame_result(timestamp=float(i), frame_path=str(p)))

        loaded = load_frame_images(results)
        assert len(loaded) == 3
        for i, (result, _) in enumerate(loaded):
            assert result["timestamp"] == float(i)


# ---------------------------------------------------------------------------
# answer_question
# ---------------------------------------------------------------------------

class TestAnswerQuestion:
    def test_returns_stripped_string(self):
        mock_response = MagicMock()
        mock_response.message.content = "  At 01:30, the whiteboard shows...  "
        frames = [(make_frame_result(), b"fake_jpeg")]

        with patch("ollama.chat", return_value=mock_response):
            result = answer_question("What is on the whiteboard?", frames)

        assert result == "At 01:30, the whiteboard shows..."

    def test_fallback_when_no_images_and_no_transcripts(self):
        with patch("ollama.chat") as mock_chat:
            result = answer_question("anything?", frames_with_images=[], transcript_results=[])

        assert "No content" in result
        mock_chat.assert_not_called()

    def test_answers_with_transcript_only_no_images(self):
        """Transcript-only result (e.g. frames missing from disk) should still answer."""
        mock_response = MagicMock()
        mock_response.message.content = "Based on the transcript..."
        transcript = make_frame_result(record_type="transcript")
        transcript["description"] = "The speaker explains the concept."

        with patch("ollama.chat", return_value=mock_response):
            result = answer_question("What is explained?", frames_with_images=[], transcript_results=[transcript])

        assert result == "Based on the transcript..."

    def test_transcript_text_in_prompt(self):
        mock_response = MagicMock()
        mock_response.message.content = "answer"
        transcript = make_frame_result(record_type="transcript")
        transcript["description"] = "spoken content here"

        with patch("ollama.chat", return_value=mock_response) as mock_chat:
            answer_question("question?", frames_with_images=[], transcript_results=[transcript])

        message = mock_chat.call_args.kwargs["messages"][0]
        assert "spoken content here" in message["content"]

    def test_prompt_contains_question(self):
        mock_response = MagicMock()
        mock_response.message.content = "answer"
        frames = [(make_frame_result(), b"jpeg_bytes")]

        with patch("ollama.chat", return_value=mock_response) as mock_chat:
            answer_question("What code is visible?", frames)

        message = mock_chat.call_args.kwargs["messages"][0]
        assert "What code is visible?" in message["content"]

    def test_prompt_contains_timestamp_labels(self):
        mock_response = MagicMock()
        mock_response.message.content = "answer"
        result = make_frame_result(timestamp=90.0)
        result["timestamp_str"] = "01:30"
        frames = [(result, b"jpeg_bytes")]

        with patch("ollama.chat", return_value=mock_response) as mock_chat:
            answer_question("any question?", frames)

        message = mock_chat.call_args.kwargs["messages"][0]
        assert "01:30" in message["content"]

    def test_uses_correct_vision_model(self):
        from src import config

        mock_response = MagicMock()
        mock_response.message.content = "answer"
        frames = [(make_frame_result(), b"jpeg")]

        with patch("ollama.chat", return_value=mock_response) as mock_chat:
            answer_question("question?", frames)

        assert mock_chat.call_args.kwargs["model"] == config.VISION_MODEL

    def test_images_not_in_message_when_transcript_only(self):
        """When there are no frame images, the message must not have an 'images' key."""
        mock_response = MagicMock()
        mock_response.message.content = "answer"
        transcript = make_frame_result(record_type="transcript")
        transcript["description"] = "words"

        with patch("ollama.chat", return_value=mock_response) as mock_chat:
            answer_question("question?", frames_with_images=[], transcript_results=[transcript])

        message = mock_chat.call_args.kwargs["messages"][0]
        assert "images" not in message


# ---------------------------------------------------------------------------
# query() — orchestrator
# ---------------------------------------------------------------------------

class TestQuery:
    def test_returns_query_result_shape(self, tmp_path):
        collection = make_collection()
        frame_file = tmp_path / "vid_frame_000000.jpg"
        frame_file.write_bytes(b"jpeg")
        collection.add(
            ids=["vid_frame_000000"],
            embeddings=[[0.0] * 768],
            documents=["A test description"],
            metadatas=[{
                "record_type": "frame",
                "video_id": "vid",
                "video_url": "https://youtube.com/watch?v=vid",
                "sequence_number": 0,
                "frame_index": 0,
                "timestamp": 0.0,
                "timestamp_str": "00:00",
                "frame_path": str(frame_file),
            }],
        )

        mock_embed = MagicMock()
        mock_embed.embedding = [0.0] * 768
        mock_chat = MagicMock()
        mock_chat.message.content = "The answer is 42."

        with patch("ollama.embeddings", return_value=mock_embed), \
             patch("ollama.chat", return_value=mock_chat):
            result = query(collection, "What is the answer?")

        assert isinstance(result["answer"], str) and len(result["answer"]) > 0
        assert isinstance(result["sources"], list) and len(result["sources"]) == 1

    def test_sources_are_in_timestamp_order(self, tmp_path):
        collection = make_collection()
        for i in range(3):
            frame_file = tmp_path / f"vid_frame_{i:06d}.jpg"
            frame_file.write_bytes(b"jpeg")
            collection.add(
                ids=[f"vid_frame_{i:06d}"],
                embeddings=[[float(i) * 0.1] * 768],
                documents=[f"Frame {i}"],
                metadatas=[{
                    "record_type": "frame",
                    "video_id": "vid",
                    "video_url": "https://youtube.com/watch?v=vid",
                    "sequence_number": i,
                    "frame_index": i,
                    "timestamp": float(i * 30),
                    "timestamp_str": f"00:{i*30:02d}",
                    "frame_path": str(frame_file),
                }],
            )

        mock_embed = MagicMock()
        mock_embed.embedding = [0.0] * 768
        mock_chat = MagicMock()
        mock_chat.message.content = "answer"

        with patch("ollama.embeddings", return_value=mock_embed), \
             patch("ollama.chat", return_value=mock_chat):
            result = query(collection, "any question?")

        timestamps = [s["timestamp"] for s in result["sources"]]
        assert timestamps == sorted(timestamps)

    def test_transcript_results_separated_from_frames(self, tmp_path):
        """query() must route transcript records to transcript_results, not frames_with_images."""
        collection = make_collection()
        collection.add(
            ids=["vid_transcript_000000"],
            embeddings=[[0.0] * 768],
            documents=["Spoken words"],
            metadatas=[{
                "record_type": "transcript",
                "video_id": "vid",
                "video_url": "https://youtube.com/watch?v=vid",
                "sequence_number": 0,
                "frame_index": -1,
                "timestamp": 0.0,
                "timestamp_str": "00:00",
                "frame_path": "",
            }],
        )

        mock_embed = MagicMock()
        mock_embed.embedding = [0.0] * 768
        mock_chat = MagicMock()
        mock_chat.message.content = "answer from transcript"

        with patch("ollama.embeddings", return_value=mock_embed), \
             patch("ollama.chat", return_value=mock_chat):
            result = query(collection, "what was said?")

        # The transcript record must appear in sources
        assert any(s["record_type"] == "transcript" for s in result["sources"])
        # The answer must be the mocked response (model was called)
        assert result["answer"] == "answer from transcript"
