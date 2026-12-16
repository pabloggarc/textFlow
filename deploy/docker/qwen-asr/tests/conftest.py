import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import qwen_asr  # noqa: F401
except ImportError:
    qwen_asr = ModuleType("qwen_asr")
    qwen_asr.Qwen3ASRModel = MagicMock()
    qwen_asr.inference = ModuleType("qwen_asr.inference")
    qwen_asr.inference.qwen3_asr = ModuleType("qwen_asr.inference.qwen3_asr")
    sys.modules.update(
        {
            "qwen_asr": qwen_asr,
            "qwen_asr.inference": qwen_asr.inference,
            "qwen_asr.inference.qwen3_asr": qwen_asr.inference.qwen3_asr,
        }
    )

try:
    import torch  # noqa: F401
except ImportError:
    sys.modules["torch"] = ModuleType("torch")
