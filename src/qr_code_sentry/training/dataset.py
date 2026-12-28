"""Assemble the final RF-DETR training set (Roboflow COCO layout, one class `qr_code`).

    train = synthetic train + Roboflow train sets (oversampled) + barcode-only negatives
    valid = synthetic valid + Roboflow valid sets + half of the BoofCV real-photo benchmark
    test  = real photos only: Roboflow test sets + the other half of BoofCV + barcode-only negatives

Images are symlinked with relative links (so the datasets directory can be moved), not copied, except BoofCV
photos, which are re-saved without their EXIF orientation tag so that pixels match the corner annotations.
Near-duplicate images across splits are reported and dropped from train.

    qr-code-sentry build-dataset --synth datasets/qr_synth --out datasets/qr_mix
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import zxingcpp
from PIL import Image

from . import RAW_DATA

CATEGORIES = [
    {"id": 0, "name": "qr", "supercategory": "none"},
    {"id": 1, "name": "qr_code", "supercategory": "qr"},
]
QR_NAMES = {"qrcode", "qr_code", "qr-code", "qr code", "qr"}


def split_of(key: str, frac: float) -> bool:
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def _dhash(g: np.ndarray) -> int:
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def dhash(path: str) -> int:
    return _dhash(cv2.imread(path, cv2.IMREAD_GRAYSCALE))


def dhash_variants(path: str) -> list[int]:
    """Hashes of the image and its flips (Roboflow train sets are often flip-augmented)."""
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return [_dhash(v) for v in (g, g[:, ::-1], g[::-1, :], g[::-1, ::-1])]


class Split:
    def __init__(self, root: Path, name: str):
        self.dir = root / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.images: list[dict] = []
        self.anns: list[dict] = []
        self.sources: Counter = Counter()

    def add(
        self, src_path: str, w: int, h: int, boxes: list[list[float]], source: str, tag: str, materialize: bool = False
    ) -> None:
        img_id = len(self.images)
        fn = f"{source}__{tag}{Path(src_path).suffix.lower()}"
        dst = self.dir / fn
        if not dst.exists():
            if materialize:
                shutil.copyfile(src_path, dst)
            else:
                os.symlink(os.path.relpath(os.path.abspath(src_path), os.path.abspath(dst.parent)), dst)
        self.images.append({"id": img_id, "file_name": fn, "width": w, "height": h, "source": source})
        for x, y, bw, bh in boxes:
            self.anns.append(
                {
                    "id": len(self.anns),
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [x, y, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
        self.sources[source] += 1

    def write(self) -> None:
        coco = {"images": self.images, "annotations": self.anns, "categories": CATEGORIES}
        (self.dir / "_annotations.coco.json").write_text(json.dumps(coco))
        print(f"{self.dir.name}: {len(self.images)} images, {len(self.anns)} boxes, {dict(self.sources)}")


def read_coco(path: Path) -> list[tuple[str, int, int, list[list[float]]]]:
    """Return (image path, w, h, QR boxes) for a Roboflow COCO export, keeping only QR categories."""
    coco = json.loads((path / "_annotations.coco.json").read_text())
    qr_ids = {c["id"] for c in coco["categories"] if c["name"].lower() in QR_NAMES and c["supercategory"] != "none"}
    boxes: dict[int, list] = {}
    for a in coco["annotations"]:
        if a["category_id"] in qr_ids:
            boxes.setdefault(a["image_id"], []).append(a["bbox"])
    return [(str(path / i["file_name"]), i["width"], i["height"], boxes.get(i["id"], [])) for i in coco["images"]]


def read_boofcv(root: Path, tmp: Path) -> list[tuple[str, int, int, list[list[float]], str]]:
    tmp.mkdir(parents=True, exist_ok=True)
    out = []
    for line in (root / "data" / "metadata.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["subset"] != "detection":
            continue
        src = root / "data" / r["file_name"]
        dst = tmp / (Path(r["file_name"]).stem + ".jpg")
        with Image.open(src) as im:  # stored pixel grid, EXIF orientation intentionally NOT applied
            w, h = im.size
            if not dst.exists():
                im.convert("RGB").save(dst, quality=95)
        boxes = []
        for quad in r["corners"]:
            q = np.array(quad, np.float32)
            x0, y0 = np.clip(q.min(0), 0, [w, h])
            x1, y1 = np.clip(q.max(0), 0, [w, h])
            boxes.append([float(x0), float(y0), float(x1 - x0), float(y1 - y0)])
        out.append((str(dst), w, h, boxes, r["category"]))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qr-code-sentry build-dataset", description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=RAW_DATA)
    ap.add_argument("--synth", default="datasets/qr_synth")
    ap.add_argument("--out", default="datasets/qr_mix")
    ap.add_argument("--real-repeat", type=int, default=4, help="oversample real train images N times")
    a = ap.parse_args(argv)

    data, out = Path(a.data), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    splits = {s: Split(out, s) for s in ("train", "valid", "test")}

    # Synthetic.
    for s in ("train", "valid"):
        sp = Path(a.synth) / s
        for path, w, h, boxes in read_coco(sp):
            splits[s].add(path, w, h, boxes, "synth", Path(path).stem)

    # Roboflow exports (keep their own splits; their augmentations were applied to train only).
    real_eval_hashes: list[int] = []
    rf_dirs = sorted(d for d in glob.glob(str(data / "rf*")) if (Path(d) / "train" / "_annotations.coco.json").exists())
    for d in rf_dirs:
        name = Path(d).name
        for s in ("valid", "test"):
            for path, w, h, boxes in read_coco(Path(d) / s):
                splits[s].add(path, w, h, boxes, name, f"{s}_{Path(path).stem}")
                real_eval_hashes.append(dhash(path))

    # BoofCV: stratified 50/50 valid/test by hashing filenames within each category.
    for path, w, h, boxes, cat in read_boofcv(data / "boofcv", out / "_boofcv_images"):
        s = "valid" if split_of(Path(path).name, 0.5) else "test"
        splits[s].add(path, w, h, boxes, "boofcv", f"{cat}_{Path(path).stem}", materialize=True)
        real_eval_hashes.append(dhash(path))

    # Roboflow train, minus near-duplicates of any eval image, oversampled.
    dropped = 0
    for d in rf_dirs:
        name = Path(d).name
        for path, w, h, boxes in read_coco(Path(d) / "train"):
            variants = dhash_variants(path)
            if any(bin(v ^ e).count("1") <= 4 for v in variants for e in real_eval_hashes):
                dropped += 1
                continue
            for k in range(a.real_repeat):
                splits["train"].add(path, w, h, boxes, name, f"train_{Path(path).stem}_r{k}")
    print(f"dropped {dropped} Roboflow train images that near-duplicate an eval image")

    # Barcode-only photos ("Dataset 3/BarCode"): negatives. Skip any in which zxing finds a QR code.
    neg = sorted(glob.glob(str(data / "Dataset 3" / "BarCode" / "*")))
    for path in neg:
        img = cv2.imread(path)
        if img is None or zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.QRCode):
            continue
        h, w = img.shape[:2]
        s = "test" if split_of(Path(path).name, 0.2) else "train"
        splits[s].add(path, w, h, [], "barcode_neg", Path(path).stem.replace(" ", "_"))

    for sp in splits.values():
        sp.write()


if __name__ == "__main__":
    main()
