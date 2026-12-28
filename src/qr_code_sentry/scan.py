"""Find and decode every QR code in a PDF or image, and report the ones that cannot be decoded as broken.

Each page is rasterized (PDFs with PDFium, so vector-drawn and embedded-image codes are both found).
zxing-cpp decodes the readable codes, and the RF-DETR detector locates every QR code on the page,
readable or not. A detected symbol that zxing-cpp cannot decode, even when retried on its own and at a
higher resolution, is reported as broken if it still shows at least one QR finder pattern (corner "eye").
That check keeps other 2D symbols out of the results; the trade-off is that a QR code with all three
finder patterns destroyed is not reported.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
import zxingcpp
from PIL import Image, ImageOps, ImageSequence

from .annotate import annotate_page
from .detector import Box, QRDetector, is_same_symbol
from .finder import has_finder_pattern

PDF_POINTS_PER_INCH = 72
PDF_SUFFIXES = {".pdf"}
DEFAULT_DPI = 300
# Extra space kept around a cropped QR code, as a fraction of its size; codes need a quiet zone to decode.
CROP_MARGIN_RATIO = 0.15
# Factor by which a page is re-rendered (or an image upscaled) to retry codes that did not decode.
SHARPER_FACTOR = 2

QR_FORMATS = (
    zxingcpp.BarcodeFormat.QRCode,
    zxingcpp.BarcodeFormat.MicroQRCode,
    zxingcpp.BarcodeFormat.RMQRCode,
)

DECODED = "decoded"
BROKEN = "broken"


@dataclass
class QRCode:
    page: int  # 1-based page (or image frame) number
    index: int  # 1-based index of the QR code on its page, in reading order
    status: str  # DECODED or BROKEN
    format: str | None  # None when the symbol could not be decoded
    text: str
    bytes_hex: str
    ec_level: str
    confidence: float | None  # detector confidence; None when only zxing-cpp found the symbol
    error: str | None  # why a broken QR code could not be decoded
    # [x0, y0, x1, y1] from the top-left of the page, in ScanResult.unit
    bbox: list[float]
    image_path: str | None = None


@dataclass
class ScanResult:
    file: str
    unit: str  # "pt" (PDF points) for PDFs, "px" (source pixels) for images
    qr_codes: list[QRCode] = field(default_factory=list)
    annotated_pages: list[str] = field(default_factory=list)

    @property
    def broken_count(self) -> int:
        return sum(qr.status == BROKEN for qr in self.qr_codes)


@dataclass
class Symbol:
    """A QR code located on a rendered page, in pixel coordinates."""

    box: Box
    result: zxingcpp.Result | None
    confidence: float | None
    error: str | None = None


@dataclass
class Page:
    number: int  # 1-based
    image: Image.Image  # grayscale
    units_per_pixel: float  # size of one pixel of `image` in ScanResult.unit
    render_sharper: Callable[[], Image.Image]  # the same page, SHARPER_FACTOR times larger


def parse_page_ranges(spec: str, page_count: int) -> list[int]:
    """Parse a 1-based page spec like "1,3-5" into sorted 0-based page indices."""
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                start_str, end_str = part.split("-", 1)
                start = int(start_str) if start_str else 1
                end = int(end_str) if end_str else page_count
            else:
                start = end = int(part)
        except ValueError:
            raise ValueError(f"invalid page range '{part}'") from None
        if start < 1 or end > page_count or start > end:
            raise ValueError(f"page range '{part}' is out of bounds (document has {page_count} pages)")
        pages.update(range(start - 1, end))
    return sorted(pages)


def render_pdf_page(page: pdfium.PdfPage, dpi: float) -> Image.Image:
    return page.render(scale=dpi / PDF_POINTS_PER_INCH, grayscale=True).to_pil().convert("L")


def iter_pdf_pages(path: Path, dpi: int, page_spec: str | None, password: str | None) -> Iterator[Page]:
    pdf = pdfium.PdfDocument(str(path), password=password)
    try:
        indices = parse_page_ranges(page_spec, len(pdf)) if page_spec else range(len(pdf))
        for i in indices:
            page = pdf[i]
            try:
                yield Page(
                    i + 1,
                    render_pdf_page(page, dpi),
                    PDF_POINTS_PER_INCH / dpi,
                    lambda page=page: render_pdf_page(page, dpi * SHARPER_FACTOR),
                )
            finally:
                page.close()
    finally:
        pdf.close()


def upscale(image: Image.Image) -> Image.Image:
    return image.resize((image.width * SHARPER_FACTOR, image.height * SHARPER_FACTOR), Image.Resampling.LANCZOS)


def iter_image_pages(path: Path, page_spec: str | None) -> Iterator[Page]:
    """Each frame of an image file (one for most formats, several for multi-page TIFFs) as a page."""
    with Image.open(path) as im:
        n_frames = getattr(im, "n_frames", 1)
        wanted = set(parse_page_ranges(page_spec, n_frames) if page_spec else range(n_frames))
        for i, frame in enumerate(ImageSequence.Iterator(im)):
            if i in wanted:
                gray = ImageOps.exif_transpose(frame).convert("L")
                yield Page(i + 1, gray, 1.0, lambda gray=gray: upscale(gray))


def read_qr_codes(image: Image.Image, return_errors: bool = False) -> list[zxingcpp.Result]:
    return zxingcpp.read_barcodes(
        image, formats=QR_FORMATS, try_rotate=True, try_downscale=True, try_invert=True, return_errors=return_errors
    )


def bounding_box(result: zxingcpp.Result) -> Box:
    pos = result.position
    corners = (pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left)
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    return min(xs), min(ys), max(xs), max(ys)


def crop_symbol(image: Image.Image, box: Box) -> Image.Image:
    x0, y0, x1, y1 = box
    margin = max(x1 - x0, y1 - y0) * CROP_MARGIN_RATIO
    return image.crop(
        (
            max(0, int(x0 - margin)),
            max(0, int(y0 - margin)),
            min(image.width, int(x1 + margin) + 1),
            min(image.height, int(y1 + margin) + 1),
        )
    )


def describe_failure(results: list[zxingcpp.Result]) -> str:
    """Explain why zxing-cpp could not decode a symbol the detector found."""
    for result in results:
        if result.error.type == zxingcpp.ErrorType.Checksum:
            return "damaged beyond what error correction can recover (checksum error)"
        if result.error.type == zxingcpp.ErrorType.Format:
            return "format information unreadable (format error)"
        if result.error.type == zxingcpp.ErrorType.Unsupported:
            return f"uses an unsupported QR feature ({result.error.message})"
    return "QR grid could not be recovered (finder, timing or alignment patterns damaged)"


def decode_region(image: Image.Image, box: Box, scale: float = 1.0) -> tuple[zxingcpp.Result | None, str | None]:
    """Decode the symbol in `box` (base pixels) on `image` rendered `scale` times larger."""
    crop = crop_symbol(image, (box[0] * scale, box[1] * scale, box[2] * scale, box[3] * scale))
    results = read_qr_codes(crop, return_errors=True)
    valid = next((r for r in results if r.valid), None)
    if valid:
        return valid, None
    return None, describe_failure(results)


def locate_symbols(image: Image.Image, detector: QRDetector) -> list[Symbol]:
    """Combine zxing-cpp decodes and detector hits into one entry per symbol."""
    regions = detector.detect(image)
    symbols = []
    matched: set[int] = set()
    for result in read_qr_codes(image):
        box = bounding_box(result)
        confidence = None
        for i, (region_box, region_confidence) in enumerate(regions):
            if i not in matched and is_same_symbol(box, region_box):
                matched.add(i)
                confidence = region_confidence
                break
        symbols.append(Symbol(box, result, confidence))
    symbols += [Symbol(box, None, confidence) for i, (box, confidence) in enumerate(regions) if i not in matched]
    return symbols


def reading_order(symbols: list[Symbol]) -> list[Symbol]:
    """Sort top-to-bottom in rows, then left-to-right within a row."""
    rows: list[list[Symbol]] = []
    for symbol in sorted(symbols, key=lambda s: s.box[1]):
        row_leader = rows[-1][0].box if rows else None
        if row_leader and symbol.box[1] < (row_leader[1] + row_leader[3]) / 2:
            rows[-1].append(symbol)
        else:
            rows.append([symbol])
    return [s for row in rows for s in sorted(row, key=lambda s: s.box[0])]


def resolve_symbols(page: Page, detector: QRDetector) -> list[Symbol]:
    """Locate the QR codes on a page and try hard to decode each one."""
    kept = []
    sharper: Image.Image | None = None
    for symbol in locate_symbols(page.image, detector):
        if symbol.result is None:
            # zxing-cpp missed it on the full page: retry the region on its own.
            symbol.result, symbol.error = decode_region(page.image, symbol.box)
        if symbol.result is None:
            # Only a symbol with a QR finder pattern is a broken QR code, not some other 2D symbol or graphic.
            if not has_finder_pattern(crop_symbol(page.image, symbol.box)):
                continue
            if sharper is None:
                sharper = page.render_sharper()
            symbol.result, symbol.error = decode_region(sharper, symbol.box, scale=sharper.width / page.image.width)
        kept.append(symbol)
    return kept


def scan_page(page: Page, detector: QRDetector) -> tuple[Image.Image, float, list[Symbol]]:
    """Return (image the boxes refer to, its units per pixel, symbols in reading order) for one page."""
    symbols = resolve_symbols(page, detector)
    if not symbols:
        # Tiny readable codes can be too coarse for zxing-cpp at the base resolution. The detector already
        # searched this page, tile by tile, so the sharper pass only needs zxing-cpp.
        sharper = page.render_sharper()
        decoded = [Symbol(bounding_box(r), r, None) for r in read_qr_codes(sharper)]
        if decoded:
            return sharper, page.units_per_pixel * page.image.width / sharper.width, reading_order(decoded)
    return page.image, page.units_per_pixel, reading_order(symbols)


def to_qr_code(page_number: int, index: int, symbol: Symbol, units_per_pixel: float) -> QRCode:
    result = symbol.result
    return QRCode(
        page=page_number,
        index=index,
        status=DECODED if result else BROKEN,
        format=result.format.name if result else None,
        text=result.text if result else "",
        bytes_hex=bytes(result.bytes).hex() if result else "",
        ec_level=result.ec_level if result else "",
        confidence=None if symbol.confidence is None else round(symbol.confidence, 3),
        error=symbol.error,
        bbox=[round(v * units_per_pixel, 2) for v in symbol.box],
    )


def iter_pages(path: Path, dpi: int, pages: str | None, password: str | None) -> tuple[str, Iterator[Page]]:
    if path.suffix.lower() in PDF_SUFFIXES:
        return "pt", iter_pdf_pages(path, dpi, pages, password)
    return "px", iter_image_pages(path, pages)


def scan(
    path: str | Path,
    detector: QRDetector | None = None,
    *,
    dpi: int = DEFAULT_DPI,
    pages: str | None = None,
    password: str | None = None,
    out_dir: str | Path | None = None,
    annotate: bool = False,
) -> ScanResult:
    """Scan a PDF or image file and return every QR code found, decoded or broken.

    `pages` is a 1-based spec such as "1,3-5". With `out_dir`, a cropped PNG of each code is saved there, and
    with `annotate` also a PNG of each page with the codes outlined.
    """
    path = Path(path)
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    detector = detector or QRDetector()
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    unit, page_iter = iter_pages(path, dpi, pages, password)
    result = ScanResult(str(path), unit)
    for page in page_iter:
        image, units_per_pixel, symbols = scan_page(page, detector)
        codes = [to_qr_code(page.number, i, s, units_per_pixel) for i, s in enumerate(symbols, start=1)]
        if out:
            for qr, symbol in zip(codes, symbols, strict=True):
                suffix = "_broken" if qr.status == BROKEN else ""
                image_path = out / f"{path.stem}_p{qr.page}_qr{qr.index}{suffix}.png"
                crop_symbol(image, symbol.box).save(image_path)
                qr.image_path = str(image_path)
            if annotate:
                page_path = out / f"{path.stem}_p{page.number}.png"
                annotate_page(image, [s.box for s in symbols], codes).save(page_path)
                result.annotated_pages.append(str(page_path))
        result.qr_codes += codes
    return result
