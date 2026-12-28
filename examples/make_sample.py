"""Generate examples/sample.pdf: a small document exercising every outcome of `qr-code-sentry scan`.

page 1  one readable QR code
page 2  a damaged QR code (finder patterns intact, data area destroyed): reported as broken
page 3  two readable QR codes, one small and one inverted (light on dark)
page 4  a Data Matrix symbol only: not a QR code, so not reported
page 5  text only

uv run python examples/make_sample.py [out.pdf]
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import segno
import zxingcpp
from PIL import Image, ImageDraw, ImageFont, ImageOps

DPI = 200
PAGE = (int(8.5 * DPI), 11 * DPI)
MARGIN = DPI // 2

READABLE_TEXT = "https://example.com/qr-code-sentry"
SMALL_TEXT = "SMALL-42"
INVERTED_TEXT = "https://example.com/inverted"


def qr_image(text: str, size: int, error: str = "m") -> Image.Image:
    """Black-on-white QR symbol, `size` pixels wide, without a quiet zone."""
    buf = io.BytesIO()
    segno.make_qr(text, error=error).save(buf, kind="png", scale=1, border=0)
    buf.seek(0)
    return Image.open(buf).convert("L").resize((size, size), Image.Resampling.NEAREST)


def damaged_qr(size: int) -> Image.Image:
    im = qr_image("https://example.com/this-one-is-damaged", size, error="l")
    draw = ImageDraw.Draw(im)
    # Destroy most of the data area while leaving the three finder patterns (7 of 29 modules wide) alone.
    lo, hi = int(size * 0.3), int(size * 0.85)
    draw.rectangle((lo, lo, hi, hi), fill=0)
    for y in range(lo, hi, max(4, size // 20)):
        draw.line((lo, y, hi, y + size // 10), fill=255, width=max(2, size // 60))
    return im


def data_matrix(size: int) -> Image.Image:
    symbol = zxingcpp.create_barcode("NOT-A-QR-CODE-123", zxingcpp.BarcodeFormat.DataMatrix)
    im = Image.fromarray(zxingcpp.write_barcode_to_image(symbol, scale=1, add_quiet_zones=False)).convert("L")
    return im.resize((size, size), Image.Resampling.NEAREST)


def page(title: str, lines: list[str]) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("L", PAGE, 255)
    draw = ImageDraw.Draw(im)
    draw.text((MARGIN, MARGIN), title, fill=0, font=ImageFont.load_default(size=DPI // 4))
    body = ImageFont.load_default(size=DPI // 9)
    for i, line in enumerate(lines):
        draw.text((MARGIN, MARGIN + DPI // 2 + i * DPI // 6), line, fill=40, font=body)
    return im, draw


def make_sample(out: Path) -> None:
    pages = []

    im, _ = page("qr-code-sentry sample, page 1", ["A readable QR code."])
    im.paste(qr_image(READABLE_TEXT, 2 * DPI), (MARGIN, 3 * DPI))
    pages.append(im)

    im, _ = page("Page 2", ["A damaged QR code: the finder patterns survive, the data does not."])
    im.paste(damaged_qr(2 * DPI), (MARGIN, 3 * DPI))
    pages.append(im)

    im, draw = page("Page 3", ["A small QR code (0.4 in) and an inverted one."])
    im.paste(qr_image(SMALL_TEXT, int(0.4 * DPI)), (MARGIN, 3 * DPI))
    inverted = ImageOps.invert(qr_image(INVERTED_TEXT, int(1.5 * DPI)))
    pad = DPI // 8
    draw.rectangle(
        (4 * DPI - pad, 3 * DPI - pad, 4 * DPI + inverted.width + pad, 3 * DPI + inverted.height + pad), fill=0
    )
    im.paste(inverted, (4 * DPI, 3 * DPI))
    pages.append(im)

    im, _ = page("Page 4", ["A Data Matrix symbol. It is not a QR code and must not be reported."])
    im.paste(data_matrix(int(1.5 * DPI)), (MARGIN, 3 * DPI))
    pages.append(im)

    im, _ = page("Page 5", ["No codes on this page at all."])
    pages.append(im)

    out.parent.mkdir(parents=True, exist_ok=True)
    pages = [p.convert("1", dither=Image.Dither.NONE) for p in pages]  # bilevel keeps the PDF small
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=DPI)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("sample.pdf")
    make_sample(target)
    print(f"wrote {target}")
