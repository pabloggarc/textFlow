import logging
from typing import Optional

from pkg.audio_client.client import WhisperClientPool
from pkg.audio_client.models import TranscriptionResult

logger = logging.getLogger("audio-worker.transcription")


class TranscriptionFlow:
    """Transcribe an audio in the requested language, or in the detected one, with the engine for that language."""

    def __init__(self, whisper: WhisperClientPool) -> None:
        self._whisper = whisper
        self._engines = {"whisper": whisper}

    def engine_for(self, language: str) -> str:
        """Name of the engine that transcribes the language."""
        return "whisper"

    def transcribe(self, audio_bytes: bytes, filename: str, language: Optional[str] = None) -> TranscriptionResult:
        if not language:
            detection = self._whisper.detect_language(audio_bytes, filename)
            language = detection.language
            logger.info(f"Detected language {language} with probability {detection.probability:.2f}")

        engine = self.engine_for(language)
        logger.info(f"Transcribing {filename} in {language} with {engine}")
        return self._engines[engine].transcribe(audio_bytes=audio_bytes, filename=filename, language=language)
