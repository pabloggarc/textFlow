from pathlib import Path

import worker

PIPELINE_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "pipeline.json"


def test_chunker_uses_configured_size(monkeypatch):
    """Test the chunker takes its size from AUDIO_CHUNK_MAX_CHARS."""
    monkeypatch.setenv("PIPELINE_CONFIG_PATH", str(PIPELINE_CONFIG))
    monkeypatch.setattr(worker, "AUDIO_CHUNK_MAX_CHARS", 900)
    monkeypatch.setattr(worker.BaseAsyncWorker, "__init__", lambda self, **kwargs: None)

    assert worker.AudioWorker().chunker.max_chars == 900
