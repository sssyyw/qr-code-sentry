"""Strip a training checkpoint down to the weights and config needed for inference.

The result loads with `torch.load(weights_only=True)` (via `rfdetr.from_checkpoint`), so users never have to
unpickle arbitrary objects.

    qr-code-sentry export train/small/checkpoint_best_total.pth train/models/qr-code-sentry-small.pth
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

RELEASE_KEYS = ("model", "args", "model_name", "rfdetr_version")


def export(src: Path, dst: Path) -> str:
    """Write the release checkpoint and return its SHA-256."""
    import rfdetr
    import torch

    # A PyTorch Lightning checkpoint written by our own training run; it holds non-tensor objects.
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    missing = [k for k in RELEASE_KEYS if k not in ckpt]
    if missing:
        raise ValueError(f"{src} is not an RF-DETR training checkpoint (missing {', '.join(missing)})")
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: ckpt[k] for k in RELEASE_KEYS}, dst)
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
