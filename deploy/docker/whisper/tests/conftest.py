import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import faster_whisper  # noqa: F401
except ImportError:
    faster_whisper = ModuleType("faster_whisper")
    faster_whisper.WhisperModel = MagicMock()
    faster_whisper.decode_audio = MagicMock()
    vad = ModuleType("faster_whisper.vad")
    vad.VadOptions = SimpleNamespace
    sys.modules.update({"faster_whisper": faster_whisper, "faster_whisper.vad": vad})
