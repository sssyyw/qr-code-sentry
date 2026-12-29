"""RF-DETR QR code detector: finds QR codes on an image, readable or not."""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path

from PIL import Image

# (x0, y0, x1, y1) in pixels
Box = tuple[float, float, float, float]

WEIGHTS_ENV = "QR_CODE_SENTRY_WEIGHTS"
WEIGHTS_REPO = "sssyyw/qr-code-sentry"
WEIGHTS_FILE = "qr-code-sentry-small.pth"
# A tag, not a branch, so later uploads to the Hub repo never change what this version of the code loads.
WEIGHTS_REVISION = "v0.1.0"
WEIGHTS_SIZE = "127 MB"
# The v0.1.0 file was exported before `export` kept rfdetr's model_config, so rfdetr cannot read the architecture
# from it and warns that it falls back to class defaults. It was trained with RFDETRSmall's defaults, which are
# these; passing them loads the identical model without the warning. Drop this with a release that has model_config.
RELEASE_MODEL_CONFIG = {"resolution": 512, "num_queries": 300, "num_select": 300, "dec_layers": 3}
DEFAULT_THRESHOLD = 0.3  # precision 0.998, recall 0.967 on the real-photo test split (MODEL_CARD.md)

# Besides the full image, the detector scans overlapping tiles of this size, so that a code that is small
# relative to the whole image is still large enough at the model's input resolution.
TILE_PX = 1280
TILE_OVERLAP = 1 / 3
# A detection this close to an inner tile edge (in model input pixels) is treated as cut off by the tile.
TILE_EDGE_MODEL_PX = 2
# Two boxes are the same symbol when this much of the smaller box lies inside the larger one.
SAME_SYMBOL_OVERLAP = 0.5
BATCH_SIZE = 8


def explicit_weights(weights: str | os.PathLike[str] | None = None) -> Path | None:
    """`weights`, else $QR_CODE_SENTRY_WEIGHTS, as a checked local path; None means the released model."""
    explicit = weights or os.environ.get(WEIGHTS_ENV)
    if not explicit:
        return None
    path = Path(explicit).expanduser()
    if not path.is_file():
        raise OSError(f"detector weights not found: {path}")
    return path


def download_release_weights() -> Path:
    """Local path of the released weights, downloading them into the Hugging Face cache on first use."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    # The revision is a tag that is never moved, so a cached copy is final: skip the Hub round trip, which would
    # also make huggingface_hub warn about unauthenticated requests on every run for users without a token.
    cached = try_to_load_from_cache(WEIGHTS_REPO, WEIGHTS_FILE, revision=WEIGHTS_REVISION)
    if isinstance(cached, str):
        return Path(cached)
    print(
        f"Downloading the detector weights ({WEIGHTS_SIZE}) from https://huggingface.co/{WEIGHTS_REPO}, "
        "one time only...",
        file=sys.stderr,
        flush=True,
    )
    try:
        return Path(hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILE, revision=WEIGHTS_REVISION))
    except Exception as e:  # network, auth or missing-file errors from the Hub client
        reason = str(e).strip().splitlines()[0]
        raise OSError(
            f"could not download the detector weights from https://huggingface.co/{WEIGHTS_REPO} ({reason}); "
            f"pass --weights or set {WEIGHTS_ENV} to a local weights file"
        ) from e


def is_same_symbol(a: Box, b: Box) -> bool:
    overlap_w = min(a[2], b[2]) - max(a[0], b[0])
    overlap_h = min(a[3], b[3]) - max(a[1], b[1])
    if overlap_w <= 0 or overlap_h <= 0:
        return False
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return overlap_w * overlap_h >= SAME_SYMBOL_OVERLAP * smaller


def tile_origins(length: int, tile: int, step: int) -> list[int]:
    if length <= tile:
        return [0]
    return [*range(0, length - tile, step), length - tile]


def detection_views(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The full image, plus overlapping tiles when the image is larger than one tile."""
    views = [(0, 0, width, height)]
    if max(width, height) > TILE_PX:
        step = int(TILE_PX * (1 - TILE_OVERLAP))
        views += [
            (x, y, min(x + TILE_PX, width), min(y + TILE_PX, height))
            for y in tile_origins(height, TILE_PX, step)
            for x in tile_origins(width, TILE_PX, step)
        ]
    return views


def touches_inner_edge(box: Box, view: tuple[int, int, int, int], width: int, height: int, edge: float) -> bool:
    """True when `box` (image coordinates) is cut off by an edge of `view` that lies inside the image."""
    x0, y0, x1, y1 = box
    vx0, vy0, vx1, vy1 = view
    return (
        (vx0 > 0 and x0 < vx0 + edge)
        or (vy0 > 0 and y0 < vy0 + edge)
        or (vx1 < width and x1 > vx1 - edge)
        or (vy1 < height and y1 > vy1 - edge)
    )


def add_region(regions: list[tuple[Box, float]], box: Box, confidence: float) -> None:
    """Add a detection, merging it with any earlier detection of the same symbol.

    Merged boxes are united, so a symbol seen in several views ends up with its full extent.
    """
    for i, (known_box, known_confidence) in enumerate(regions):
        if is_same_symbol(box, known_box):
            union = (
                min(box[0], known_box[0]),
                min(box[1], known_box[1]),
                max(box[2], known_box[2]),
                max(box[3], known_box[3]),
            )
            regions[i] = (union, max(confidence, known_confidence))
            return
    regions.append((box, confidence))


class QRDetector:
    """Fine-tuned RF-DETR model that locates QR codes, including damaged ones zxing-cpp cannot read."""

    def __init__(
        self,
        weights: str | os.PathLike[str] | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        device: str | None = None,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        path = explicit_weights(weights)
        kwargs = {"device": device} if device else {}
        if path is None:
            path = download_release_weights()
            kwargs |= RELEASE_MODEL_CONFIG
        logging.getLogger("rf-detr").setLevel(logging.WARNING)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # torch.jit deprecation noise from dependencies
            # supervision (used by rfdetr) works without OpenCV, which only the training extra installs.
            warnings.filterwarnings("ignore", message=r"OpenCV .* is not installed", category=UserWarning)
            import rfdetr
            import supervision  # noqa: F401  # imported here so its import-time warning is filtered

            model = rfdetr.from_checkpoint(path, **kwargs)
        self.resolution: int = model.model_config.resolution
        # The inference-only snapshot rfdetr recommends for prediction; flexible batch size, no compile step.
        self.model = model.inference(compile=False)
        self.threshold = threshold

    def predict(self, images: list[Image.Image]) -> list[list[tuple[Box, float]]]:
        """Run the model on each image as a whole; return (box, confidence) per detection, per image."""
        out: list[list[tuple[Box, float]]] = []
        for start in range(0, len(images), BATCH_SIZE):
            batch = images[start : start + BATCH_SIZE]
            shrunk, scales = [], []
            for im in batch:
                # The model resizes its input to `resolution` px without antialiasing; downscaling here with
                # area averaging first keeps fine module patterns from aliasing away.
                scale = min(1.0, self.resolution / max(im.size))
                size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
                shrunk.append(im.convert("RGB").resize(size, Image.Resampling.BOX))
                scales.append((im.width / size[0], im.height / size[1]))
            detections = self.model.predict(shrunk, threshold=self.threshold)
            if not isinstance(detections, list):
                detections = [detections]
            for det, (sx, sy) in zip(detections, scales, strict=True):
                out.append(
                    [
                        ((float(x0) * sx, float(y0) * sy, float(x1) * sx, float(y1) * sy), float(c))
                        for (x0, y0, x1, y1), c in zip(det.xyxy, det.confidence, strict=True)
                    ]
                )
        return out

    def detect(self, image: Image.Image) -> list[tuple[Box, float]]:
        """Return (box, confidence) in `image`'s pixel coordinates for every QR code, one entry per symbol."""
        width, height = image.size
        views = detection_views(width, height)
        regions: list[tuple[Box, float]] = []
        for view, found in zip(views, self.predict([image.crop(v) for v in views]), strict=True):
            vx0, vy0, vx1, vy1 = view
            edge = TILE_EDGE_MODEL_PX * max(vx1 - vx0, vy1 - vy0) / self.resolution
            for (x0, y0, x1, y1), confidence in found:
                box = (x0 + vx0, y0 + vy0, x1 + vx0, y1 + vy0)
                if touches_inner_edge(box, view, width, height, edge):
                    continue  # only part of the symbol is in this tile
                add_region(regions, box, confidence)
        return regions
