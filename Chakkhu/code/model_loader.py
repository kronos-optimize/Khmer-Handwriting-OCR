"""Model/source resolution for Chakkhu.

Local loading is the default. Hub loading is enabled explicitly with
CHAKKHU_HF_REPO_ID (and optional CHAKKHU_HF_REVISION).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

try:
    from .model import Chakkhu, Config
    from .tokenizer import ClusterTokenizer
except ImportError:
    from model import Chakkhu, Config
    from tokenizer import ClusterTokenizer


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _first_existing(candidates) -> Path | None:
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


def resolve_assets(model_path: Path, source_was_downloaded: bool = False):
    root = repository_root()
    if model_path.is_file():
        assets_dir = model_path.parent
    else:
        assets_dir = model_path

    config_path = _first_existing([
        assets_dir / "config.json",
        root / "configs" / "config.json",
    ])
    tokenizer_path = _first_existing([
        assets_dir / "tokenizer.json",
        root / "original_model" / "tokenizer.json",
    ])
    if config_path is None:
        raise FileNotFoundError("Chakkhu config.json was not found.")
    if tokenizer_path is None:
        raise FileNotFoundError("Chakkhu tokenizer.json was not found.")
    return config_path, tokenizer_path


def resolve_model_source() -> tuple[Path, bool]:
    """Return (source path, whether it was downloaded from the Hub)."""
    repo_id = os.getenv("CHAKKHU_HF_REPO_ID")
    configured_path = os.getenv("CHAKKHU_MODEL_PATH")

    if configured_path:
        path = Path(configured_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(
                f"CHAKKHU_MODEL_PATH does not exist: {path}"
            )
        return path, False

    if repo_id:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "CHAKKHU_HF_REPO_ID requires the huggingface_hub package."
            ) from exc
        revision = os.getenv("CHAKKHU_HF_REVISION")
        checkpoint_name = os.getenv(
            "CHAKKHU_HF_CHECKPOINT_FILENAME", "best_chakkhu_model.pt"
        )
        cache_dir = os.getenv("CHAKKHU_HF_CACHE_DIR")
        folder = Path(snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=[
                checkpoint_name,
                "model.safetensors",
                "config.json",
                "tokenizer.json",
                "configs/*",
            ],
        ))
        checkpoint = folder / checkpoint_name
        if checkpoint.exists():
            return checkpoint, True
        safetensors = folder / "model.safetensors"
        if safetensors.exists():
            return safetensors, True
        raise FileNotFoundError(
            f"Downloaded repository did not contain {checkpoint_name} or model.safetensors."
        )

    default = repository_root() / "checkpoints" / "best_chakkhu_model.pt"
    if not default.exists():
        raise FileNotFoundError(
            f"Default Chakkhu checkpoint was not found: {default}"
        )
    return default, False


def load_chakkhu(device: str | None = None):
    """Load Chakkhu from CHAKKHU_MODEL_PATH or from optional Hub configuration."""
    source, downloaded = resolve_model_source()
    config_path, tokenizer_path = resolve_assets(source, downloaded)
    cfg = Config(**json.loads(config_path.read_text(encoding="utf-8")))
    tokenizer = ClusterTokenizer.load(tokenizer_path)
    model = Chakkhu(cfg)

    if source.is_dir():
        safetensors = source / "model.safetensors"
        checkpoints = sorted(source.glob("*.pt"))
        if safetensors.exists():
            from safetensors.torch import load_file
            model.load_state_dict(load_file(safetensors))
        elif checkpoints:
            checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
            state_dict = (
                checkpoint["model_state_dict"]
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
                else checkpoint
            )
            model.load_state_dict(state_dict)
        else:
            raise FileNotFoundError(
                f"Local model directory has no model.safetensors or .pt checkpoint: {source}"
            )
    elif source.suffix.lower() in (".safetensors",):
        from safetensors.torch import load_file
        model.load_state_dict(load_file(source))
    else:
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(selected_device).eval(), tokenizer
