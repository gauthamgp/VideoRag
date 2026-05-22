"""Tests for src/utils.py"""

import pytest
from src.utils import (
    format_timestamp,
    extract_video_id,
    build_frame_id,
    build_frame_filename,
    build_transcript_id,
)


class TestFormatTimestamp:
    def test_zero(self):
        assert format_timestamp(0.0) == "00:00"

    def test_exactly_one_minute(self):
        assert format_timestamp(60.0) == "01:00"

    def test_ninety_seconds(self):
        assert format_timestamp(90.0) == "01:30"

    def test_float_truncates(self):
        # 90.9 should truncate to 90, not round to 91
        assert format_timestamp(90.9) == "01:30"

    def test_long_video(self):
        # 61 minutes 1 second — no hours component, just rolls over
        assert format_timestamp(3661) == "61:01"

    def test_single_digit_seconds_padded(self):
        assert format_timestamp(65) == "01:05"


class TestExtractVideoId:
    def test_standard_url(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_url_without_www(self):
        url = "https://youtube.com/watch?v=dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_url_with_extra_params(self):
        # Playlist and timestamp params must not pollute the video ID
        url = "https://youtube.com/watch?v=dQw4w9WgXcQ&list=PLabc&t=30"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_short_url(self):
        url = "https://youtu.be/dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_short_url_with_timestamp(self):
        url = "https://youtu.be/dQw4w9WgXcQ?t=30"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_invalid_url_raises(self):
        with pytest.raises(ValueError, match="Could not extract"):
            extract_video_id("https://vimeo.com/123456")

    def test_empty_string_raises(self):
        with pytest.raises((ValueError, Exception)):
            extract_video_id("")


class TestBuildFrameId:
    def test_zero_padding_six_digits(self):
        assert build_frame_id("abc123", 0) == "abc123_frame_000000"

    def test_frame_900(self):
        assert build_frame_id("dQw4w9WgXcQ", 900) == "dQw4w9WgXcQ_frame_000900"

    def test_large_frame_index(self):
        # 6-digit limit: frame 123456 should not overflow
        result = build_frame_id("vid", 123456)
        assert result == "vid_frame_123456"

    def test_lexicographic_order_matches_chronological(self):
        # Alphabetical sort of IDs must equal chronological sort
        ids = [build_frame_id("v", i) for i in [0, 900, 1800, 2700]]
        assert ids == sorted(ids)


class TestBuildFrameFilename:
    def test_adds_jpg_extension(self):
        assert build_frame_filename("abc", 0) == "abc_frame_000000.jpg"

    def test_consistent_with_frame_id(self):
        # Filename must be frame_id + ".jpg" — never diverge
        video_id, frame_index = "dQw4w9WgXcQ", 900
        frame_id = build_frame_id(video_id, frame_index)
        filename = build_frame_filename(video_id, frame_index)
        assert filename == f"{frame_id}.jpg"


class TestBuildTranscriptId:
    def test_zero_seconds(self):
        assert build_transcript_id("abc123", 0.0) == "abc123_transcript_000000"

    def test_thirty_seconds(self):
        assert build_transcript_id("dQw4w9WgXcQ", 30.0) == "dQw4w9WgXcQ_transcript_000030"

    def test_float_truncates_to_int(self):
        # 90.9 seconds → 90 in the ID
        assert build_transcript_id("vid", 90.9) == "vid_transcript_000090"

    def test_no_collision_with_frame_id(self):
        # A transcript at second 0 must not collide with frame at index 0
        transcript_id = build_transcript_id("vid", 0)
        frame_id = build_frame_id("vid", 0)
        assert transcript_id != frame_id

    def test_lexicographic_order_matches_chronological(self):
        ids = [build_transcript_id("v", t) for t in [0, 30, 60, 90]]
        assert ids == sorted(ids)
