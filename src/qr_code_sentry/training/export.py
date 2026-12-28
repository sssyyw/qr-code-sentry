"""Strip a training checkpoint down to the weights and config needed for inference.

The result loads with `torch.load(weights_only=True)` (via `rfdetr.from_checkpoint`), so users never have to
unpickle arbitrary objects. Absolute file paths in the training config (dataset and output directories, ...) are
blanked, so a published file does not reveal the machine it was trained on.

    qr-code-sentry export train/small/checkpoint_best_total.pth train/models/qr-code-sentry-small.pth
"""

from __future__ import annotations

import argparse
import hashlib
import ntpath
import posixpath
from pathlib import Path
from typing import Any

# model_config holds the trained architecture (resolution, num_queries, ...); without it rfdetr rebuilds the class
# defaults around the weights and warns on every load.
RELEASE_KEYS = ("model", "args", "model_name", "model_config", "rfdetr_version")


def is_local_path(value: str) -> bool:
    return posixpath.isabs(value) or ntpath.isabs(value) or value.startswith("~")


def scrub_paths(value: Any) -> Any:
    """Copy of `value` with every absolute or home-relative path string, at any depth, replaced by ""."""
    if isinstance(value, str):
        return "" if is_local_path(value) else value
    if isinstance(value, dict):
        return {k: scrub_paths(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(scrub_paths(v) for v in value)
    return value


def release_checkpoint(ckpt: dict[str, Any], src: str | Path) -> dict[str, Any]:
    """The keys of a training checkpoint that inference needs, with local file paths blanked."""
    missing = [k for k in RELEASE_KEYS if k not in ckpt]
    if missing:
        raise ValueError(
            f"{src} lacks {', '.join(missing)}; export a checkpoint written by the rfdetr version in uv.lock "
            "(older ones dropped model_config from checkpoint_best_total.pth)"
        )
    return {k: scrub_paths(ckpt[k]) if k in ("args", "model_config") else ckpt[k] for k in RELEASE_KEYS}


def export(src: Path, dst: Path) -> str:
    """Write the release checkpoint and return its SHA-256."""
    import rfdetr
    import torch

    # A PyTorch Lightning checkpoint written by our own training run; it holds non-tensor objects.
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    release = release_checkpoint(ckpt, src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(release, dst)
    rfdetr.from_checkpoint(dst)  # fails here, not for users, if the file does not load safely
    return hashlib.sha256(dst.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qr-code-sentry export", description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=Path, help="training checkpoint, e.g. train/small/checkpoint_best_total.pth")
    ap.add_argument("out", type=Path, help="release weights file to write")
    a = ap.parse_args(argv)
    digest = export(a.checkpoint, a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB), sha256 {digest}")


if __name__ == "__main__":
    main()
