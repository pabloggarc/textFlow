"""Descarga HF (modo --only): revisión fijada y descarga directa a dir plano.

huggingface_hub se sustituye por un módulo falso que registra las llamadas.
"""
import sys
from pathlib import Path
from types import ModuleType

import pytest

import download_models as dm


@pytest.fixture()
def hub(tmp_path, monkeypatch):
    calls = []

    def snapshot_download(repo, revision=None, cache_dir=None, local_dir=None):
        calls.append({"repo": repo, "revision": revision, "cache_dir": cache_dir, "local_dir": local_dir})
        target = Path(local_dir) if local_dir else Path(cache_dir) / "snap"
        job = next(job for job in dm.HF_JOBS.values() if job["repo"] == repo)
        for name in job["required"]:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_text("x")
        return str(target)

    fake = ModuleType("huggingface_hub")
    fake.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setattr(dm, "STAGING_DIR", tmp_path)
    monkeypatch.setattr(dm, "HF_CACHE_DIR", tmp_path / "huggingface_cache")
    return calls


def test_qwen_jobs_download_pinned_revision_into_flat_dirs(hub, tmp_path):
    assert dm.run_hf_jobs(["qwen-asr", "qwen-forcedaligner"])

    assert hub == [
        {
            "repo": "Qwen/Qwen3-ASR-1.7B",
            "revision": "7278e1e70fe206f11671096ffdd38061171dd6e5",
            "cache_dir": None,
            "local_dir": tmp_path / "qwen3-asr-1.7b",
        },
        {
            "repo": "Qwen/Qwen3-ForcedAligner-0.6B",
            "revision": "c7cbfc2048c462b0d63a45797104fc9db3ad62b7",
            "cache_dir": None,
            "local_dir": tmp_path / "qwen3-forcedaligner-0.6b",
        },
    ]
    assert (tmp_path / "qwen3-asr-1.7b" / "model-00001-of-00002.safetensors").is_file()
    assert not (tmp_path / "huggingface_cache").exists()


def test_flat_dir_already_complete_is_not_downloaded_again(hub):
    dm.run_hf_jobs(["qwen-asr"])
    dm.run_hf_jobs(["qwen-asr"])

    assert len(hub) == 1


def test_jobs_without_local_dir_keep_the_hf_cache(hub, tmp_path):
    assert dm.run_hf_jobs(["whisper"])

    assert hub == [
        {
            "repo": dm.WHISPER_REPO,
            "revision": None,
            "cache_dir": tmp_path / "huggingface_cache" / "hub",
            "local_dir": None,
        }
    ]
