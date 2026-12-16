import pytest
from fastapi.testclient import TestClient

import app.main as whisper


class FakeModel:
    def __init__(self, error: Exception | None = None):
        self.calls = []
        self.error = error

    def detect_language(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return "es", 0.97, [("es", 0.97), ("en", 0.02)]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(whisper, "decode_audio", lambda file: file.read())
    return TestClient(whisper.app)


def test_detect_language_returns_language_and_probability(client, monkeypatch):
    """Test the endpoint returns the detected language, using the same voice filter as /transcribe."""
    model = FakeModel()
    monkeypatch.setattr(whisper, "_model", model)

    response = client.post("/detect-language", files={"audio": ("audio.wav", b"audio bytes")})

    assert response.status_code == 200
    assert response.json() == {"language": "es", "probability": 0.97}
    assert model.calls == [{"audio": b"audio bytes", "vad_filter": True, "vad_parameters": whisper.VAD_OPTIONS}]


def test_detect_language_failure_returns_500(client, monkeypatch):
    """Test a model error is reported as a server error."""
    monkeypatch.setattr(whisper, "_model", FakeModel(error=RuntimeError("broken")))

    response = client.post("/detect-language", files={"audio": ("audio.wav", b"audio bytes")})

    assert response.status_code == 500
    assert "Language detection failed" in response.json()["detail"]
