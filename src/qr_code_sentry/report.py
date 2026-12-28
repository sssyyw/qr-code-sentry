"""Human-readable, Markdown and JSON reports of a scan."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

from .scan import BROKEN, QRCode, ScanResult


def summary_line(result: ScanResult) -> str:
    if not result.qr_codes:
        return f"No QR code found in {result.file}"
    broken = result.broken_count
    broken_note = f" ({broken} broken)" if broken else ""
    return f"Found {len(result.qr_codes)} QR code(s){broken_note} in {result.file}"


def qr_heading(qr: QRCode) -> str:
    title = f"Page {qr.page}, QR #{qr.index}"
    if qr.status == BROKEN:
        return f"{title} (BROKEN, detection confidence {qr.confidence})"
    return f"{title} ({qr.format}, EC level {qr.ec_level or '-'})"


def format_human(result: ScanResult) -> str:
    lines = [summary_line(result)]
    for qr in result.qr_codes:
        lines += ["", qr_heading(qr), f"  Position ({result.unit}): {qr.bbox}"]
        if qr.image_path:
            lines.append(f"  Image: {qr.image_path}")
        lines.append(f"  Error: {qr.error}" if qr.status == BROKEN else f"  Text: {qr.text}")
    return "\n".join(lines)


def md_code_span(text: str) -> str:
    """Wrap single-line text in a code span that survives any backticks inside it."""
    fence = "`" * (longest_backtick_run(text) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def longest_backtick_run(text: str) -> int:
    longest = run = 0
    for ch in text:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    return longest


def md_text_item(text: str) -> str:
    """Render decoded QR text as a list item Markdown shows verbatim (URLs stay clickable)."""
    if not text:
        return "- Text: (empty)"
    if text.startswith(("http://", "https://")) and not any(ch.isspace() or ch in "<>" for ch in text):
        return f"- Text: <{text}>"
    if "\n" not in text and "\r" not in text:
        return f"- Text: {md_code_span(text)}"
    fence = "`" * max(3, longest_backtick_run(text) + 1)
    body = "\n".join(f"  {line}" for line in text.splitlines())
    return f"- Text:\n\n  {fence}text\n{body}\n  {fence}"


def format_markdown(result: ScanResult, md_path: Path) -> str:
    lines = [f"# QR codes in {Path(result.file).name}", "", summary_line(result)]
    for qr in result.qr_codes:
        lines += ["", f"## {qr_heading(qr)}", "", f"- Position ({result.unit}): {qr.bbox}"]
        if qr.image_path:
            lines.append(f"- Image: {qr.image_path}")
        if qr.status == BROKEN:
            lines.append(f"- Error: {qr.error}")
        else:
            lines.append(md_text_item(qr.text))
            if not qr.text and qr.bytes_hex:
                lines.append(f"- Bytes (hex): {md_code_span(qr.bytes_hex)}")
        if qr.image_path:
            # Link relative to the report so it renders wherever the pair is moved.
            rel = Path(os.path.relpath(qr.image_path, md_path.parent)).as_posix()
            lines += ["", f"![Page {qr.page}, QR #{qr.index}](<{rel}>)"]
    return "\n".join(lines) + "\n"


def write_markdown(result: ScanResult, md_path: Path) -> None:
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(format_markdown(result, md_path), encoding="utf-8")


def to_json(result: ScanResult) -> dict:
    return {
        "file": result.file,
        "unit": result.unit,
        "found": bool(result.qr_codes),
        "broken_count": result.broken_count,
        "qr_codes": [asdict(qr) for qr in result.qr_codes],
        "annotated_pages": result.annotated_pages,
    }


def format_json(results: list[ScanResult]) -> str:
    return json.dumps([to_json(r) for r in results], indent=2, ensure_ascii=False)
