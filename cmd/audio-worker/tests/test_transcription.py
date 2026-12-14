from unittest.mock import MagicMock

from transcription import TranscriptionFlow

from pkg.audio_client.models import LanguageDetection, TranscriptionResult


def _whisper(detected: str = "es") -> MagicMock:
    whisper = MagicMock()
    whisper.detect_language.return_value = LanguageDetection(language=detected, probability=0.9)
    whisper.transcribe.return_value = TranscriptionResult(text="hola", language=detected)
    return whisper


def test_requested_language_skips_detection():
    """Test a language in the request is passed to the engine without detecting it."""
    whisper = _whisper()

    TranscriptionFlow(whisper=whisper).transcribe(b"audio", "a.wav", language="ru")

    whisper.detect_language.assert_not_called()
    whisper.transcribe.assert_called_once_with(audio_bytes=b"audio", filename="a.wav", language="ru")


def test_detected_language_is_passed_to_the_engine():
    """Test the language is detected first when the request has none."""
    whisper = _whisper(detected="zh")

    result = TranscriptionFlow(whisper=whisper).transcribe(b"audio", "a.wav")

    whisper.detect_language.assert_called_once_with(b"audio", "a.wav")
    whisper.transcribe.assert_called_once_with(audio_bytes=b"audio", filename="a.wav", language="zh")
    assert result.text == "hola"


def test_every_language_goes_to_whisper():
    """Test whisper is the engine for every language until another engine exists."""
    flow = TranscriptionFlow(whisper=_whisper())

    assert {flow.engine_for(language) for language in ("es", "ru", "zh", "en")} == {"whisper"}
