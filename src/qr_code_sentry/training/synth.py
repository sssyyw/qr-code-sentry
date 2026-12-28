"""Generate a synthetic QR-code detection dataset in Roboflow COCO layout.

Clean, full-frame QR images (Kaggle sets + freshly generated codes) are warped and composited onto
COCO photos. Each box is the QR *symbol* (finder-pattern outer edges, no quiet zone), which matches
how the BoofCV real-photo benchmark is annotated. Non-QR barcodes are pasted as unlabeled distractors.

Sources are split by identity (payload id / background file) so no QR or background is shared across
train/valid/test.

    qr-code-sentry synth --out datasets/qr_synth --train 20000 --valid 1500 --test 1500
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import string
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import segno
import zxingcpp

from . import RAW_DATA

SPLITS = ("train", "valid", "test")
CATEGORIES = [
    {"id": 0, "name": "qr", "supercategory": "none"},
    {"id": 1, "name": "qr_code", "supercategory": "qr"},
]
DISTRACTOR_FORMATS = ["DataMatrix", "Aztec", "PDF417", "Code128", "EAN13", "Code39", "ITF"]


def split_of(key: str, valid_frac: float = 0.1, test_frac: float = 0.1) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else "valid" if h < test_frac + valid_frac else "train"


@dataclass(frozen=True)
class QrSource:
    path: str | None  # None -> generate with segno
    key: str  # identity used for splitting
    origin: str  # coledie | benign | malicious | segno


def collect_sources(data: Path, per_class: int, n_segno: int, seed: int) -> dict[str, list[QrSource]]:
    rng = random.Random(seed)
    out: dict[str, list[QrSource]] = {s: [] for s in SPLITS}
    for p in sorted(glob.glob(str(data / "qr_dataset" / "*.png"))):
        payload = Path(p).stem.split("-")[0]  # all 4 versions of a payload stay together
        out[split_of("coledie" + payload)].append(QrSource(p, payload, "coledie"))
    for cls in ("benign", "malicious"):
        files = sorted(glob.glob(str(data / "QR codes" / cls / cls / "*.png")))
        for p in rng.sample(files, min(per_class, len(files))):
            out[split_of(cls + Path(p).stem)].append(QrSource(p, Path(p).stem, cls))
    for i in range(n_segno):
        out[split_of(f"segno{i}")].append(QrSource(None, f"segno{i}", "segno"))
    return out


def collect_backgrounds(coco_dir: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    for p in sorted(glob.glob(str(coco_dir / "*.jpg"))):
        out[split_of("bg" + Path(p).name)].append(p)
    return out


# ---------------------------------------------------------------- QR symbol rendering


def random_payload(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.6:
        host = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(4, 14)))
        path = "/".join(
            "".join(rng.choices(string.ascii_letters + string.digits, k=rng.randint(2, 12)))
            for _ in range(rng.randint(0, 4))
        )
        scheme = rng.choice(["http", "https"])
        www = rng.choice(["", "www."])
        tld = rng.choice(["com", "net", "org", "io", "de", "cn", "ru", "xyz"])
        return f"{scheme}://{www}{host}.{tld}/{path}"
    if kind < 0.8:
        return "".join(rng.choices(string.digits, k=rng.randint(4, 40)))
    return "".join(rng.choices(string.ascii_letters + string.digits + " .,:-/?=&", k=rng.randint(5, 300)))


def render_segno(rng: random.Random) -> np.ndarray:
    qr = segno.make_qr(random_payload(rng), error=rng.choice("lmqh"), boost_error=False)
    m = np.array(qr.matrix, dtype=np.uint8)  # 1 = dark, no quiet zone
    img = np.where(m == 1, 0, 255).astype(np.uint8)
    scale = max(1, 400 // img.shape[0])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(img, 4 * scale, 4 * scale, 4 * scale, 4 * scale, cv2.BORDER_CONSTANT, value=255)


def load_symbol(src: QrSource, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Return (gray image incl. quiet zone, symbol corners 4x2 in that image)."""
    gray = render_segno(rng) if src.path is None else cv2.imread(src.path, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(gray < 128)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    # Keep a random amount of quiet zone (0..4 modules-ish) so models do not rely on a white margin.
    mod = max(1.0, (x1 - x0) / 25)
    q = int(rng.uniform(0, 4) * mod)
    X0, Y0 = max(0, x0 - q), max(0, y0 - q)
    X1, Y1 = min(gray.shape[1], x1 + q), min(gray.shape[0], y1 + q)
    crop = gray[Y0:Y1, X0:X1]
    corners = np.float32([[x0 - X0, y0 - Y0], [x1 - X0, y0 - Y0], [x1 - X0, y1 - Y0], [x0 - X0, y1 - Y0]])
    return crop, corners


def colorize(gray: np.ndarray, rng: random.Random) -> np.ndarray:
    dark = np.array([0, 0, 0], np.float32)
    light = np.array([255, 255, 255], np.float32)
    r = rng.random()
    if r < 0.25:  # tinted dark modules
        dark = np.array([rng.randint(0, 110) for _ in range(3)], np.float32)
    elif r < 0.4:  # tinted light background (paper, cardboard)
        light = np.array([rng.randint(170, 255) for _ in range(3)], np.float32)
    elif r < 0.45:  # inverted (light modules on dark)
        dark, light = light * 0.95, np.array([rng.randint(0, 60) for _ in range(3)], np.float32)
    a = (gray.astype(np.float32) / 255.0)[..., None]
    return (dark * (1 - a) + light * a).astype(np.uint8)


def render_distractor(rng: random.Random) -> np.ndarray | None:
    fmt = rng.choice(DISTRACTOR_FORMATS)
    try:
        if fmt == "EAN13":
            content = "".join(rng.choices(string.digits, k=12))
        elif fmt == "ITF":
            content = "".join(rng.choices(string.digits, k=2 * rng.randint(3, 8)))
        else:
            content = "".join(rng.choices(string.ascii_uppercase + string.digits, k=rng.randint(4, 30)))
        bc = zxingcpp.create_barcode(content, getattr(zxingcpp, fmt))
        img = np.array(zxingcpp.write_barcode_to_image(bc, scale=rng.randint(2, 5)))
        return cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    except Exception:  # noqa: BLE001 - some random contents are invalid for a format; just skip
        return None


# ---------------------------------------------------------------- compositing


def random_homography(
    w: int, h: int, side: float, cx: float, cy: float, rng: random.Random, max_persp: float = 0.22
) -> np.ndarray:
    """Map the patch (w x h) to a rotated, perspective-jittered quad of approx `side` px centred at (cx, cy)."""
    s = side / max(w, h)
    ang = rng.uniform(0, 2 * math.pi) if rng.random() < 0.5 else rng.gauss(0, 0.25)
    ca, sa = math.cos(ang), math.sin(ang)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    c = src - np.float32([w / 2, h / 2])
    rot = np.stack([c[:, 0] * ca - c[:, 1] * sa, c[:, 0] * sa + c[:, 1] * ca], 1) * s
    persp = rng.choice([0.0, 0.25, 0.5, 1.0]) * max_persp * min(w, h) * s
    dst = (
        rot
        + np.float32([cx, cy])
        + np.float32([[rng.uniform(-persp, persp), rng.uniform(-persp, persp)] for _ in range(4)])
    )
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))


def light_patch(patch: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = patch.shape[:2]
    p = patch.astype(np.float32)
    if rng.random() < 0.5:  # linear lighting gradient / shadow
        gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        a = rng.uniform(0, 2 * math.pi)
        g = 1 + rng.uniform(0.1, 0.5) * (gx * math.cos(a) + gy * math.sin(a))
        p *= g[..., None]
    if rng.random() < 0.2:  # specular glare
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.1, 0.4) * max(w, h)
        gx, gy = np.meshgrid(np.arange(w), np.arange(h))
        p += 200 * rng.uniform(0.4, 1) * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * r * r))[..., None]
    return np.clip(p, 0, 255).astype(np.uint8)


def footprint(shape: tuple[int, int], H: np.ndarray, canvas_hw: tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(np.full(shape, 255, np.uint8), H, canvas_hw[::-1], flags=cv2.INTER_LINEAR)


def paste(canvas: np.ndarray, patch: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Warp patch onto canvas with a slightly feathered mask. Returns the binary mask of the pasted area."""
    Hc, Wc = canvas.shape[:2]
    warped = cv2.warpPerspective(patch, H, (Wc, Hc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = footprint(patch.shape[:2], H, (Hc, Wc))
    soft = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255.0
    canvas[:] = (canvas * (1 - soft) + warped * soft).astype(np.uint8)
    return mask > 127


def load_background(path: str, rng: random.Random) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    long_side = rng.choice([640, 768, 896, 1024])
    s = long_side / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()
    return img


def degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.3:
        k = rng.choice([3, 5, 7, 9, 13])
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        img = cv2.filter2D(img, -1, cv2.warpAffine(kernel, M, (k, k)))
    elif rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 2.0))
    if rng.random() < 0.2:  # low-res camera
        s = rng.uniform(0.35, 0.8)
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    f = img.astype(np.float32) * rng.uniform(0.6, 1.3) + rng.uniform(-30, 30)
    if rng.random() < 0.5:
        f += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(2, 12), img.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def make_image(args: tuple) -> tuple[dict, list[dict]]:
    idx, split, out_dir, srcs, bgs, seed = args
    rng = random.Random(f"{seed}-{split}-{idx}")
    canvas = load_background(rng.choice(bgs), rng)
    Hc, Wc = canvas.shape[:2]
    occupied = np.zeros((Hc, Wc), bool)
    anns: list[dict] = []
    n_qr = 0 if rng.random() < 0.08 else rng.choices([1, 2, 3, 4, 6], [45, 25, 15, 10, 5])[0]

    for _ in range(rng.randint(0, 2)):  # distractor barcodes, unlabeled
        d = render_distractor(rng)
        if d is None:
            continue
        side = rng.uniform(0.08, 0.4) * min(Hc, Wc)
        H = random_homography(d.shape[1], d.shape[0], side, rng.uniform(0, Wc), rng.uniform(0, Hc), rng, max_persp=0.1)
        if (footprint(d.shape[:2], H, (Hc, Wc)) > 127).sum() < 64:
            continue
        occupied |= paste(canvas, light_patch(colorize(d, rng), rng), H)

    for _ in range(n_qr):
        src = rng.choice(srcs)
        gray, corners = load_symbol(src, rng)
        # Log-uniform symbol size: 2.5%..70% of the short side.
        side = math.exp(rng.uniform(math.log(0.025), math.log(0.7))) * min(Hc, Wc)
        for _attempt in range(10):
            cx, cy = rng.uniform(side * 0.3, Wc - side * 0.3), rng.uniform(side * 0.3, Hc - side * 0.3)
            H = random_homography(gray.shape[1], gray.shape[0], side, cx, cy, rng)
            quad = cv2.perspectiveTransform(corners[None], H)[0]
            x0, y0 = quad.min(0)
            x1, y1 = quad.max(0)
            vx0, vy0, vx1, vy1 = max(x0, 0), max(y0, 0), min(x1, Wc), min(y1, Hc)
            if vx1 - vx0 < 8 or vy1 - vy0 < 8:
                continue
            visible = (vx1 - vx0) * (vy1 - vy0) / max(1e-6, (x1 - x0) * (y1 - y0))
            if visible < 0.6:
                continue
            fp = footprint(gray.shape[:2], H, (Hc, Wc)) > 127
            if (fp & occupied).sum() > 0.01 * fp.sum():  # never cover or tuck under another pasted code
                continue
            occupied |= paste(canvas, light_patch(colorize(gray, rng), rng), H)
            anns.append(
                {
                    "bbox": [float(vx0), float(vy0), float(vx1 - vx0), float(vy1 - vy0)],
                    "origin": src.origin,
                    "quad": quad.round(2).tolist(),
                }
            )
            break

    if anns and rng.random() < 0.15:  # partial occluder over one code (finger, sticker)
        bx, by, bw, bh = rng.choice(anns)["bbox"]
        ow, oh = bw * rng.uniform(0.1, 0.3), bh * rng.uniform(0.1, 0.3)
        ox, oy = bx + rng.uniform(0, bw - ow), by + rng.uniform(0, bh - oh)
        color = tuple(int(c) for c in np.random.default_rng(idx).integers(0, 255, 3))
        cv2.ellipse(
            canvas,
            (int(ox + ow / 2), int(oy + oh / 2)),
            (int(ow / 2), int(oh / 2)),
            rng.uniform(0, 180),
            0,
            360,
            color,
            -1,
        )

    canvas = degrade(canvas, rng)
    fn = f"{split}_{idx:06d}.jpg"
    cv2.imwrite(str(Path(out_dir) / split / fn), canvas, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45, 95)])
    return {"file_name": fn, "width": Wc, "height": Hc}, anns


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qr-code-sentry synth", description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=RAW_DATA)
    ap.add_argument("--out", default="datasets/qr_synth")
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--valid", type=int, default=1500)
    ap.add_argument("--test", type=int, default=1500)
    ap.add_argument("--per-class", type=int, default=15000, help="QR images sampled from each of benign/malicious")
    ap.add_argument("--segno", type=int, default=20000, help="freshly generated QR codes")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    data, out = Path(a.data), Path(a.out)
    srcs = collect_sources(data, a.per_class, a.segno, a.seed)
    bgs = collect_backgrounds(data / "coco" / "val2017")
    counts = {"train": a.train, "valid": a.valid, "test": a.test}
    for split in SPLITS:
        (out / split).mkdir(parents=True, exist_ok=True)
        jobs = [(i, split, str(out), srcs[split], bgs[split], a.seed) for i in range(counts[split])]
        coco = {"images": [], "annotations": [], "categories": CATEGORIES}
        with Pool(a.workers) as pool:
            for img_id, (img, anns) in enumerate(pool.imap(make_image, jobs, chunksize=16)):
                coco["images"].append({"id": img_id, **img})
                for ann in anns:
                    x, y, w, h = ann["bbox"]
                    coco["annotations"].append(
                        {
                            "id": len(coco["annotations"]),
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": [x, y, w, h],
                            "area": w * h,
                            "iscrowd": 0,
                            "segmentation": [],
                            "origin": ann["origin"],
                            "quad": ann["quad"],
                        }
                    )
        (out / split / "_annotations.coco.json").write_text(json.dumps(coco))
        print(
            f"{split}: {len(coco['images'])} images, {len(coco['annotations'])} QR boxes, "
            f"{len(srcs[split])} QR sources, {len(bgs[split])} backgrounds"
        )


if __name__ == "__main__":
    main()
