"""QR finder pattern ("eye") check, used to tell broken QR codes from other 2D symbols."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

# Dark/light/dark/light/dark run widths across the center of a QR finder pattern,
# and how far (as a fraction) each run may deviate from its ideal width.
FINDER_RATIOS = np.array([1, 1, 3, 1, 1], dtype=float)
FINDER_TOLERANCE = 0.5


def otsu_threshold(gray: np.ndarray) -> int:
    """Gray level that best splits the image into dark and light pixels."""
    probabilities = np.bincount(gray.ravel(), minlength=256) / gray.size
    dark_weight = np.cumsum(probabilities)
    dark_mean_sum = np.cumsum(probabilities * np.arange(256))
    total_mean = dark_mean_sum[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between_class_variance = (total_mean * dark_weight - dark_mean_sum) ** 2 / (dark_weight * (1 - dark_weight))
    return int(np.nanargmax(between_class_variance))


def line_runs(line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run-length encode a boolean line into (starts, lengths, values)."""
    starts = np.concatenate(([0], np.flatnonzero(line[1:] != line[:-1]) + 1))
    lengths = np.diff(np.concatenate((starts, [line.size])))
    return starts, lengths, line[starts]


def finder_windows(lengths: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Indices i where runs i..i+4 are dark/light/dark/light/dark in 1:1:3:1:1."""
    if lengths.size < len(FINDER_RATIOS):
        return np.empty(0, dtype=int)
    windows = sliding_window_view(lengths, len(FINDER_RATIOS)).astype(float)
    module = windows.sum(axis=1, keepdims=True) / FINDER_RATIOS.sum()
    ideal = module * FINDER_RATIOS
    proportional = np.all(np.abs(windows - ideal) < ideal * FINDER_TOLERANCE, axis=1)
    starts_dark = values[: len(windows)]
    return np.flatnonzero(proportional & starts_dark & (module[:, 0] >= 1))


def cross_check(line: np.ndarray, center: int) -> float | None:
    """Module size if a finder pattern is centered at `center` along `line`."""
    starts, lengths, values = line_runs(line)
    i = int(np.searchsorted(starts, center, side="right")) - 1
    if i < 2 or i + 2 >= lengths.size:
        return None
    window = slice(i - 2, i + 3)
    if not finder_windows(lengths[window], values[window]).size:
        return None
    return lengths[window].sum() / FINDER_RATIOS.sum()


def count_finder_patterns(dark: np.ndarray) -> int:
    """Count QR finder patterns (the three corner "eyes") in a binarized image.

    A candidate must show the 1:1:3:1:1 profile horizontally, vertically and
    diagonally through its center, like ZXing's finder pattern search, and must
    repeat over at least one module's worth of rows.
    """
    height, width = dark.shape
    clusters: list[list[float]] = []  # [sum x, sum y, sum module, rows]
    for y in range(height):
        starts, lengths, values = line_runs(dark[y])
        for i in finder_windows(lengths, values):
            module = lengths[i : i + 5].sum() / FINDER_RATIOS.sum()
            x = int(starts[i + 2] + lengths[i + 2] // 2)
            vertical = cross_check(dark[:, x], y)
            if vertical is None or abs(vertical - module) > module * FINDER_TOLERANCE:
                continue
            diagonal = np.arange(-min(x, y), min(width - x, height - y))
            if cross_check(dark[y + diagonal, x + diagonal], -diagonal[0]) is None:
                continue
            for cluster in clusters:
                rows = cluster[3]
                if abs(cluster[0] / rows - x) < 2 * module and abs(cluster[1] / rows - y) < 2 * module:
                    cluster[0] += x
                    cluster[1] += y
                    cluster[2] += module
                    cluster[3] += 1
                    break
            else:
                clusters.append([x, y, module, 1])
    return sum(rows >= module_sum / rows for _, _, module_sum, rows in clusters)


def has_finder_pattern(image: Image.Image) -> bool:
    """True when the image shows at least one QR finder pattern, in either polarity."""
    gray = np.asarray(image.convert("L"))
    if gray.min() == gray.max():
        return False
    dark = gray <= otsu_threshold(gray)
    return count_finder_patterns(dark) > 0 or count_finder_patterns(~dark) > 0
