"""Fine-tune RF-DETR on the QR dataset.

qr-code-sentry train --model small --epochs 20            # full run
qr-code-sentry train --model small --epochs 1 --pilot     # timing pilot on a subset
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

# Cap the MPS allocator (fraction of torch.mps.recommended_max_memory(), ~52 GB on a 64 GB Mac). Without a cap
# the process grows past physical RAM over hours and the run stalls in swap instead of failing. Must be set
# before torch is imported; override by exporting the variables yourself.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")

import rfdetr  # noqa: E402

MODELS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_pilot(src: Path, dst: Path, n_train: int, n_valid: int) -> Path:
    """Subset of the dataset (symlinked images) for quick timing runs."""
    if dst.exists():
        shutil.rmtree(dst)
    rng = random.Random(0)
    for split, n in (("train", n_train), ("valid", n_valid), ("test", n_valid)):
        coco = json.loads((src / split / "_annotations.coco.json").read_text())
        keep = rng.sample(coco["images"], min(n, len(coco["images"])))
        ids = {i["id"] for i in keep}
        (dst / split).mkdir(parents=True)
        for im in keep:
            target = (src / split / im["file_name"]).resolve()
            os.symlink(os.path.relpath(target, (dst / split).resolve()), dst / split / im["file_name"])
        coco["images"] = keep
        coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
        (dst / split / "_annotations.coco.json").write_text(json.dumps(coco))
    return dst


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qr-code-sentry train", description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=MODELS, default="small")
    ap.add_argument("--dataset", default="datasets/qr_mix")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--pilot", action="store_true", help="train on a 1,600-image subset to time an epoch")
    a = ap.parse_args(argv)

    dataset = Path(a.dataset)
    if a.pilot:
        dataset = make_pilot(dataset, Path("datasets/_pilot"), 1600, 300)
    out = a.out or f"train/{a.model}{'_pilot' if a.pilot else ''}"

    model = getattr(rfdetr, MODELS[a.model])()
    t0 = time.time()
    model.train(
        dataset_dir=str(dataset),
        output_dir=out,
        device=a.device or default_device(),
        epochs=a.epochs,
        batch_size=a.batch_size,
        grad_accum_steps=a.grad_accum,
        lr=a.lr,
        lr_encoder=a.lr * 1.5,
        warmup_epochs=0 if a.pilot else 1,
        num_workers=a.workers,
        checkpoint_interval=5,
        early_stopping=not a.pilot,
        tensorboard=True,
        resume=a.resume,
    )
    print(f"TRAIN_SECONDS {time.time() - t0:.0f}")


if __name__ == "__main__":  # required on macOS: DataLoader workers are spawned, not forked
    main()
