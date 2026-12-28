"""Draw detected QR codes onto a page image."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:
    from .detector import Box
    from .scan import QRCode

DECODED_COLOR = (0, 153, 68)
BROKEN_COLOR = (220, 0, 48)
LABEL_MAX_CHARS = 60


def label_for(qr: QRCode) -> str:
    if qr.status == "broken":
        return f"#{qr.index} BROKEN"
    text = qr.text.replace("\n", " ")
    if len(text) > LABEL_MAX_CHARS:
        text = text[: LABEL_MAX_CHARS - 3] + "..."
    return f"#{qr.index} {text}"


def annotate_page(image: Image.Image, boxes: list[Box], codes: list[QRCode]) -> Image.Image:
    """Copy of `image` with each code outlined, green when decoded and red when broken, and labeled."""
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    line = max(2, out.width // 400)
    font = ImageFont.load_default(size=max(14, out.width // 70))
    for (x0, y0, x1, y1), qr in zip(boxes, codes, strict=True):
        color = BROKEN_COLOR if qr.status == "broken" else DECODED_COLOR
        draw.rectangle((x0, y0, x1, y1), outline=color, width=line)
        label = label_for(qr)
        lx0, ly0, lx1, ly1 = draw.textbbox((0, 0), label, font=font)
        w, h = lx1 - lx0 + 2 * line, ly1 - ly0 + 2 * line
        x = max(0, min(x0, out.width - w))  # keep the label on the page
        y = y0 - h if y0 >= h else min(y1, out.height - h)  # above the box, else below it
        draw.rectangle((x, y, x + w, y + h), fill=color)
        draw.text((x + line - lx0, y + line - ly0), label, fill="white", font=font)
    return out
