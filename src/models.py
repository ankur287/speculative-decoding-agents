"""Resolve model references from configs/pairs.yaml to local files, recording revisions."""
from __future__ import annotations

from pathlib import Path

from src.common import ROOT
from src.configs import ModelRef


def _local(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def _resolved_sha(repo: str, revision: str | None) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo, revision=revision).sha
    except Exception:  # offline or private: the requested revision is still recorded
        return None


def resolve_model(ref: ModelRef, cache_dir: str | None = None) -> tuple[str, dict]:
    """Return (local GGUF path, info dict). Downloads from the Hub if no local path is set."""
    if ref.path:
        p = _local(ref.path)
        if not p.exists():
            raise FileNotFoundError(f"model file not found: {p}")
        return str(p), {
            "path": str(p), "repo": ref.repo, "file": ref.file, "revision": ref.revision,
            "resolved_revision": None, "size_bytes": p.stat().st_size,
        }
    if not ref.repo or not ref.file:
        raise ValueError(f"model ref needs either path or repo+file: {ref}")
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(repo_id=ref.repo, filename=ref.file, revision=ref.revision, cache_dir=cache_dir)
    return local, {
        "path": local, "repo": ref.repo, "file": ref.file, "revision": ref.revision,
        "resolved_revision": _resolved_sha(ref.repo, ref.revision),
        "size_bytes": Path(local).stat().st_size,
    }


def resolve_mlx_model(ref: ModelRef, cache_dir: str | None = None) -> tuple[str, dict]:
    """Return (local snapshot dir, info dict) for an MLX model repo."""
    if ref.path:
        p = _local(ref.path)
        if not p.exists():
            raise FileNotFoundError(f"MLX model dir not found: {p}")
        return str(p), {"path": str(p), "repo": ref.repo, "revision": ref.revision, "resolved_revision": None}
    if not ref.repo:
        raise ValueError(f"MLX model ref needs path or repo: {ref}")
    from huggingface_hub import snapshot_download

    local = snapshot_download(repo_id=ref.repo, revision=ref.revision, cache_dir=cache_dir)
    return local, {
        "path": local, "repo": ref.repo, "revision": ref.revision,
        "resolved_revision": _resolved_sha(ref.repo, ref.revision),
    }
