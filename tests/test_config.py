"""Tests for src/config.py — settings loading and validation."""

import importlib

import pytest


class TestDefaults:
    def test_model_names_are_correct(self):
        from src import config
        assert config.VISION_MODEL == "llava:7b"
        assert config.EMBED_MODEL == "nomic-embed-text"

    def test_embed_dim_is_768(self):
        from src import config
        assert config.EMBED_DIM == 768

    def test_frame_interval_default(self):
        from src import config
        assert config.FRAME_INTERVAL_SECONDS == 30

    def test_top_k_default(self):
        from src import config
        assert config.TOP_K_RESULTS == 6

    def test_jpeg_quality_is_reasonable(self):
        from src import config
        assert 1 <= config.JPEG_QUALITY <= 100

    def test_paths_are_path_objects(self):
        from pathlib import Path
        from src import config
        assert isinstance(config.FRAMES_DIR, Path)
        assert isinstance(config.VIDEOS_DIR, Path)

    def test_collection_name_is_string(self):
        from src import config
        assert isinstance(config.COLLECTION_NAME, str)
        assert len(config.COLLECTION_NAME) > 0


class TestEnvOverrides:
    def test_frame_interval_override(self, monkeypatch):
        monkeypatch.setenv("FRAME_INTERVAL_SECONDS", "10")
        # Config reads env at import time, so we reload the module
        import src.config as cfg
        importlib.reload(cfg)
        assert cfg.FRAME_INTERVAL_SECONDS == 10

    def test_top_k_override(self, monkeypatch):
        monkeypatch.setenv("TOP_K_RESULTS", "5")
        import src.config as cfg
        importlib.reload(cfg)
        assert cfg.TOP_K_RESULTS == 5
