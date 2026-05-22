"""
Tests for src/ingest.py.

All Ollama calls and yt-dlp are mocked — no real network calls.
ChromaDB uses an EphemeralClient so tests are self-contained.
"""

import os
import uuid
import textwrap
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open

import pytest

os.environ["CHROMA_TELEMETRY"] = "false"
import chromadb

from src.ingest import (
    FrameRecord,
    TranscriptChunk,
    extract_frames,
    describe_frame,
    embed_text,
    download_transcript,
    _parse_vtt,
    is_video_indexed,
    ingest,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_collection() -> chromadb.Collection:
    client = chromadb.EphemeralClient()
    return client.get_or_create_collection(
        name=f"test_frames_{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"},
    )


def make_frame_record(
    tmp_path: Path,
    sequence_number: int = 0,
    frame_index: int = 0,
) -> FrameRecord:
    frame_file = tmp_path / "test_frame.jpg"
    frame_file.write_bytes(b"fake_jpeg")
    return FrameRecord(
        video_id="testvid",
        video_url="https://youtube.com/watch?v=testvid",
        frame_index=frame_index,
        sequence_number=sequence_number,
        timestamp=float(frame_index),
        timestamp_str="00:00",
        path=frame_file,
    )


# ---------------------------------------------------------------------------
# extract_frames
# ---------------------------------------------------------------------------

class TestExtractFrames:
    def test_extracts_correct_number_of_frames(self, tmp_path):
        fps = 30.0
        total_frames = int(fps * 90)

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.side_effect = lambda prop: {
            0x0005: fps,
            0x0007: float(total_frames),
        }.get(prop, 0)

        call_count = 0
        def fake_read():
            nonlocal call_count
            call_count += 1
            if call_count <= total_frames:
                return True, np.zeros((2, 2, 3), dtype=np.uint8)
            return False, None
        fake_cap.read.side_effect = fake_read

        with patch("cv2.VideoCapture", return_value=fake_cap), \
             patch("cv2.imwrite", return_value=True):
            frames = extract_frames(tmp_path / "test.mp4", "testvid", tmp_path / "frames", 30)

        assert len(frames) == 3

    def test_frames_are_in_chronological_order(self, tmp_path):
        fps = 10.0
        total_frames = 30

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.side_effect = lambda prop: {0x0005: fps, 0x0007: float(total_frames)}.get(prop, 0)

        call_count = 0
        def fake_read():
            nonlocal call_count
            call_count += 1
            if call_count <= total_frames:
                return True, np.zeros((2, 2, 3), dtype=np.uint8)
            return False, None
        fake_cap.read.side_effect = fake_read

        with patch("cv2.VideoCapture", return_value=fake_cap), \
             patch("cv2.imwrite", return_value=True):
            frames = extract_frames(tmp_path / "test.mp4", "testvid", tmp_path / "frames", 10)

        assert [f["sequence_number"] for f in frames] == list(range(len(frames)))

    def test_raises_if_video_cannot_be_opened(self, tmp_path):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = False

        with patch("cv2.VideoCapture", return_value=fake_cap):
            with pytest.raises(RuntimeError, match="could not open"):
                extract_frames(tmp_path / "missing.mp4", "vid", tmp_path / "frames")

    def test_frame_path_uses_video_id_prefix(self, tmp_path):
        fps = 1.0
        total_frames = 2

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.side_effect = lambda prop: {0x0005: fps, 0x0007: float(total_frames)}.get(prop, 0)

        call_count = 0
        def fake_read():
            nonlocal call_count
            call_count += 1
            if call_count <= total_frames:
                return True, np.zeros((2, 2, 3), dtype=np.uint8)
            return False, None
        fake_cap.read.side_effect = fake_read

        with patch("cv2.VideoCapture", return_value=fake_cap), \
             patch("cv2.imwrite", return_value=True):
            frames = extract_frames(tmp_path / "test.mp4", "myvid", tmp_path / "frames", 1)

        for frame in frames:
            assert frame["path"].name.startswith("myvid_frame_")


# ---------------------------------------------------------------------------
# describe_frame
# ---------------------------------------------------------------------------

class TestDescribeFrame:
    def test_returns_stripped_text(self):
        mock_response = MagicMock()
        mock_response.message.content = "  A whiteboard with equations.  "

        with patch("ollama.chat", return_value=mock_response), \
             patch("builtins.open", mock_open(read_data=b"fake_jpeg_bytes")):
            result = describe_frame(Path("/fake/frame.jpg"))

        assert result == "A whiteboard with equations."

    def test_calls_correct_model(self):
        from src import config

        mock_response = MagicMock()
        mock_response.message.content = "description"

        with patch("ollama.chat", return_value=mock_response) as mock_chat, \
             patch("builtins.open", mock_open(read_data=b"bytes")):
            describe_frame(Path("/fake/frame.jpg"))

        assert mock_chat.call_args.kwargs["model"] == config.VISION_MODEL


# ---------------------------------------------------------------------------
# embed_text
# ---------------------------------------------------------------------------

class TestEmbedText:
    def test_returns_list_of_floats(self):
        mock_response = MagicMock()
        mock_response.embedding = [0.1] * 768

        with patch("ollama.embeddings", return_value=mock_response):
            result = embed_text("some text")

        assert result == [0.1] * 768

    def test_passes_text_to_model(self):
        mock_response = MagicMock()
        mock_response.embedding = [0.0] * 768

        with patch("ollama.embeddings", return_value=mock_response) as mock_embed:
            embed_text("my description")

        assert mock_embed.call_args.kwargs["prompt"] == "my description"

    def test_uses_correct_embed_model(self):
        from src import config

        mock_response = MagicMock()
        mock_response.embedding = [0.0] * 768

        with patch("ollama.embeddings", return_value=mock_response) as mock_embed:
            embed_text("text")

        assert mock_embed.call_args.kwargs["model"] == config.EMBED_MODEL


# ---------------------------------------------------------------------------
# download_transcript
# ---------------------------------------------------------------------------

class TestDownloadTranscript:
    def test_returns_path_when_vtt_file_created(self, tmp_path):
        vtt_file = tmp_path / "testvid.en.vtt"

        def fake_download(url_list):
            vtt_file.write_text("WEBVTT\n\n")

        with patch("yt_dlp.YoutubeDL") as mock_ydl_cls:
            mock_ydl = MagicMock()
            mock_ydl.__enter__ = MagicMock(return_value=mock_ydl)
            mock_ydl.__exit__ = MagicMock(return_value=False)
            mock_ydl.download.side_effect = fake_download
            mock_ydl_cls.return_value = mock_ydl

            result = download_transcript(
                "https://youtube.com/watch?v=testvid",
                "testvid",
                tmp_path,
            )

        assert result == vtt_file

    def test_returns_none_when_no_vtt_created(self, tmp_path):
        with patch("yt_dlp.YoutubeDL") as mock_ydl_cls:
            mock_ydl = MagicMock()
            mock_ydl.__enter__ = MagicMock(return_value=mock_ydl)
            mock_ydl.__exit__ = MagicMock(return_value=False)
            mock_ydl_cls.return_value = mock_ydl

            result = download_transcript(
                "https://youtube.com/watch?v=novtt",
                "novtt",
                tmp_path,
            )

        assert result is None

    def test_returns_none_on_ydl_exception(self, tmp_path):
        with patch("yt_dlp.YoutubeDL") as mock_ydl_cls:
            mock_ydl = MagicMock()
            mock_ydl.__enter__ = MagicMock(return_value=mock_ydl)
            mock_ydl.__exit__ = MagicMock(return_value=False)
            mock_ydl.download.side_effect = Exception("network error")
            mock_ydl_cls.return_value = mock_ydl

            result = download_transcript("https://youtube.com/watch?v=err", "err", tmp_path)

        assert result is None


# ---------------------------------------------------------------------------
# _parse_vtt
# ---------------------------------------------------------------------------

SAMPLE_VTT = textwrap.dedent("""\
    WEBVTT
    Kind: captions
    Language: en

    00:00:00.000 --> 00:00:02.000 align:start position:0%
    Hello and welcome

    00:00:02.000 --> 00:00:05.000 align:start position:0%
    to this video about mathematics.

    00:00:35.000 --> 00:00:38.000 align:start position:0%
    Now let's talk about derivatives.

    00:01:05.000 --> 00:01:08.000 align:start position:0%
    The key insight is continuity.
""")

INLINE_TAG_VTT = textwrap.dedent("""\
    WEBVTT

    00:00:02.000 --> 00:00:05.000
    <00:00:02.000><c>Hello</c><00:00:03.000><c> world</c>

    00:00:05.000 --> 00:00:05.000
    Hello world
""")


class TestParseVtt:
    def test_returns_transcript_chunks(self, tmp_path):
        vtt = tmp_path / "test.en.vtt"
        vtt.write_text(SAMPLE_VTT)
        chunks = _parse_vtt(vtt, "vid", "http://x.com", chunk_seconds=30)
        assert len(chunks) > 0
        assert all(isinstance(c, dict) for c in chunks)

    def test_chunks_contain_text(self, tmp_path):
        vtt = tmp_path / "test.en.vtt"
        vtt.write_text(SAMPLE_VTT)
        chunks = _parse_vtt(vtt, "vid", "http://x.com", chunk_seconds=30)
        assert all(len(c["text"]) > 0 for c in chunks)

    def test_groups_into_30s_windows(self, tmp_path):
        vtt = tmp_path / "test.en.vtt"
        vtt.write_text(SAMPLE_VTT)
        chunks = _parse_vtt(vtt, "vid", "http://x.com", chunk_seconds=30)
        # Cues at 0s, 2s, 35s, 65s → three windows: [0-30), [30-60), [60+)
        assert len(chunks) == 3

    def test_strips_inline_tags(self, tmp_path):
        vtt = tmp_path / "inline.en.vtt"
        vtt.write_text(INLINE_TAG_VTT)
        chunks = _parse_vtt(vtt, "vid", "http://x.com", chunk_seconds=30)
        assert chunks
        assert "<" not in chunks[0]["text"]

    def test_deduplicates_consecutive_identical_lines(self, tmp_path):
        dup_vtt = textwrap.dedent("""\
            WEBVTT

            00:00:01.000 --> 00:00:03.000
            same line

            00:00:03.000 --> 00:00:05.000
            same line

            00:00:05.000 --> 00:00:07.000
            different line
        """)
        vtt = tmp_path / "dup.en.vtt"
        vtt.write_text(dup_vtt)
        chunks = _parse_vtt(vtt, "vid", "http://x.com", chunk_seconds=30)
        combined = " ".join(c["text"] for c in chunks)
        # "same line" should appear once, not twice
        assert combined.count("same line") == 1

    def test_returns_empty_for_header_only_vtt(self, tmp_path):
        vtt = tmp_path / "empty.en.vtt"
        vtt.write_text("WEBVTT\nKind: captions\n\n")
        chunks = _parse_vtt(vtt, "vid", "http://x.com", chunk_seconds=30)
        assert chunks == []

    def test_chunks_have_correct_video_id(self, tmp_path):
        vtt = tmp_path / "test.en.vtt"
        vtt.write_text(SAMPLE_VTT)
        chunks = _parse_vtt(vtt, "myvid", "http://x.com", chunk_seconds=30)
        assert all(c["video_id"] == "myvid" for c in chunks)

    def test_timestamps_are_in_order(self, tmp_path):
        vtt = tmp_path / "test.en.vtt"
        vtt.write_text(SAMPLE_VTT)
        chunks = _parse_vtt(vtt, "vid", "http://x.com", chunk_seconds=30)
        starts = [c["start_time"] for c in chunks]
        assert starts == sorted(starts)


# ---------------------------------------------------------------------------
# is_video_indexed
# ---------------------------------------------------------------------------

class TestIsVideoIndexed:
    def test_returns_false_for_empty_collection(self):
        assert is_video_indexed(make_collection(), "nonexistent") is False

    def test_returns_true_after_adding_frame_record(self):
        collection = make_collection()
        collection.add(
            ids=["testvid_frame_000000"],
            embeddings=[[0.0] * 768],
            documents=["A test frame"],
            metadatas=[{"video_id": "testvid", "video_url": "http://x.com",
                        "record_type": "frame"}],
        )
        assert is_video_indexed(collection, "testvid") is True

    def test_returns_true_after_adding_transcript_record(self):
        collection = make_collection()
        collection.add(
            ids=["testvid_transcript_000000"],
            embeddings=[[0.0] * 768],
            documents=["Spoken words"],
            metadatas=[{"video_id": "testvid", "video_url": "http://x.com",
                        "record_type": "transcript"}],
        )
        assert is_video_indexed(collection, "testvid") is True

    def test_different_video_id_returns_false(self):
        collection = make_collection()
        collection.add(
            ids=["vid_a_frame_000000"],
            embeddings=[[0.0] * 768],
            documents=["Frame from video A"],
            metadatas=[{"video_id": "vid_a", "video_url": "http://x.com",
                        "record_type": "frame"}],
        )
        assert is_video_indexed(collection, "vid_b") is False


# ---------------------------------------------------------------------------
# ingest() — orchestrator
# ---------------------------------------------------------------------------

class TestIngest:
    def _make_fake_frames(self, frames_dir: Path) -> list[FrameRecord]:
        fake_frames = []
        for i, (idx, ts) in enumerate([(0, "00:00"), (30, "00:01")]):
            p = frames_dir / f"testvid_frame_{idx:06d}.jpg"
            p.write_bytes(b"fake_jpeg")
            fake_frames.append(FrameRecord(
                video_id="testvid",
                video_url="https://youtube.com/watch?v=testvid",
                frame_index=idx,
                sequence_number=i,
                timestamp=float(idx),
                timestamp_str=ts,
                path=p,
            ))
        return fake_frames

    def test_happy_path_indexes_frames_and_transcript(self, tmp_path):
        collection = make_collection()
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        fake_frames = self._make_fake_frames(frames_dir)

        fake_chunks = [
            TranscriptChunk(
                video_id="testvid",
                video_url="https://youtube.com/watch?v=testvid",
                start_time=0.0,
                end_time=30.0,
                timestamp_str="00:00",
                text="Hello and welcome",
            )
        ]

        with patch("src.ingest.download_video", return_value=(tmp_path / "testvid.mp4", "testvid")), \
             patch("src.ingest.extract_frames", return_value=fake_frames), \
             patch("src.ingest.download_transcript", return_value=tmp_path / "testvid.en.vtt"), \
             patch("src.ingest._parse_vtt", return_value=fake_chunks), \
             patch("src.ingest.describe_frame", return_value="A frame description."), \
             patch("src.ingest.embed_text", return_value=[0.0] * 768):

            result = ingest("https://youtube.com/watch?v=testvid", tmp_path, collection)

        assert len(result) == 2
        # 2 frames + 1 transcript chunk
        assert collection.count() == 3

    def test_frame_records_have_record_type_frame(self, tmp_path):
        collection = make_collection()
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        fake_frames = self._make_fake_frames(frames_dir)

        with patch("src.ingest.download_video", return_value=(tmp_path / "testvid.mp4", "testvid")), \
             patch("src.ingest.extract_frames", return_value=fake_frames), \
             patch("src.ingest.download_transcript", return_value=None), \
             patch("src.ingest.describe_frame", return_value="desc."), \
             patch("src.ingest.embed_text", return_value=[0.0] * 768):

            ingest("https://youtube.com/watch?v=testvid", tmp_path, collection)

        records = collection.get(where={"video_id": "testvid"})
        for meta in records["metadatas"]:
            assert meta["record_type"] == "frame"

    def test_no_transcript_when_download_returns_none(self, tmp_path):
        collection = make_collection()
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        fake_frames = self._make_fake_frames(frames_dir)

        with patch("src.ingest.download_video", return_value=(tmp_path / "testvid.mp4", "testvid")), \
             patch("src.ingest.extract_frames", return_value=fake_frames), \
             patch("src.ingest.download_transcript", return_value=None), \
             patch("src.ingest.describe_frame", return_value="desc."), \
             patch("src.ingest.embed_text", return_value=[0.0] * 768):

            ingest("https://youtube.com/watch?v=testvid", tmp_path, collection)

        # Only frame records — no transcript chunks
        assert collection.count() == len(fake_frames)

    def test_skips_download_when_already_indexed(self, tmp_path):
        collection = make_collection()
        collection.add(
            ids=["testvid_frame_000000"],
            embeddings=[[0.0] * 768],
            documents=["desc"],
            metadatas=[{
                "record_type": "frame",
                "video_id": "testvid",
                "video_url": "https://youtube.com/watch?v=testvid",
                "sequence_number": 0,
                "frame_index": 0,
                "timestamp": 0.0,
                "timestamp_str": "00:00",
                "frame_path": str(tmp_path / "frame.jpg"),
            }],
        )

        with patch("src.ingest.download_video") as mock_dl, \
             patch("src.ingest.extract_frames") as mock_ex:
            ingest("https://youtube.com/watch?v=testvid", tmp_path, collection)

        mock_dl.assert_not_called()
        mock_ex.assert_not_called()

    def test_progress_callback_called_per_frame(self, tmp_path):
        collection = make_collection()
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        p = frames_dir / "testvid_frame_000000.jpg"
        p.write_bytes(b"jpeg")
        fake_frames = [FrameRecord(
            video_id="testvid", video_url="https://youtube.com/watch?v=testvid",
            frame_index=0, sequence_number=0, timestamp=0.0,
            timestamp_str="00:00", path=p,
        )]

        calls = []
        with patch("src.ingest.download_video", return_value=(tmp_path / "v.mp4", "testvid")), \
             patch("src.ingest.extract_frames", return_value=fake_frames), \
             patch("src.ingest.download_transcript", return_value=None), \
             patch("src.ingest.describe_frame", return_value="desc."), \
             patch("src.ingest.embed_text", return_value=[0.0] * 768):

            ingest("https://youtube.com/watch?v=testvid", tmp_path, collection,
                   progress_callback=lambda c, t, m: calls.append((c, t, m)))

        assert calls == [(1, 1, "00:00")]
