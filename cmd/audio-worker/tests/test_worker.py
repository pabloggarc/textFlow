from pathlib import Path

import pytest
import worker

PIPELINE_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "pipeline.json"


@pytest.fixture
def audio_worker(monkeypatch):
    monkeypatch.setenv("PIPELINE_CONFIG_PATH", str(PIPELINE_CONFIG))
    monkeypatch.setattr(worker.BaseAsyncWorker, "__init__", lambda self, **kwargs: None)
    return worker.AudioWorker


def test_chunker_uses_configured_size(audio_worker, monkeypatch):
    """Test the chunker takes its size from AUDIO_CHUNK_MAX_CHARS."""
    monkeypatch.setattr(worker, "AUDIO_CHUNK_MAX_CHARS", 900)

    assert audio_worker().chunker.max_chars == 900


def test_qwen_is_used_only_when_configured(audio_worker, monkeypatch):
    """Test Chinese goes to Qwen only when QWEN_URLS points to a deployed service."""
    monkeypatch.delenv("QWEN_URLS", raising=False)
    assert audio_worker().transcription.engine_for("zh") == "whisper"

    monkeypatch.setenv("QWEN_URLS", "http://qwen-asr:8080")
    assert audio_worker().transcription.engine_for("zh") == "qwen"
