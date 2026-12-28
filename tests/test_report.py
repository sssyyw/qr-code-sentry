import json
from pathlib import Path

from qr_code_sentry.report import format_human, format_json, format_markdown, md_text_item
from qr_code_sentry.scan import BROKEN, DECODED, QRCode, ScanResult


def code(**kw) -> QRCode:
    base = dict(
        page=1,
        index=1,
        status=DECODED,
        format="QRCode",
        text="hi",
        bytes_hex="6869",
        ec_level="M",
        confidence=0.9,
        error=None,
        bbox=[1.0, 2.0, 3.0, 4.0],
    )
    return QRCode(**{**base, **kw})


def test_md_text_item():
    assert md_text_item("https://example.com/a") == "- Text: <https://example.com/a>"
    assert md_text_item("has `tick`") == "- Text: `` has `tick` ``"
    assert md_text_item("") == "- Text: (empty)"
    assert md_text_item("a\nb") == "- Text:\n\n  ```text\n  a\n  b\n  ```"


def test_markdown_links_images_relative_to_the_report(tmp_path: Path):
    result = ScanResult("doc.pdf", "pt", [code(image_path=str(tmp_path / "crops" / "doc_p1_qr1.png"))])
    md = format_markdown(result, tmp_path / "doc.md")
    assert "](<crops/doc_p1_qr1.png>)" in md
    assert "Found 1 QR code(s) in doc.pdf" in md


def test_human_and_json_report_broken_codes():
    broken = code(index=2, status=BROKEN, format=None, text="", bytes_hex="", ec_level="", error="damaged")
    result = ScanResult("scan.png", "px", [code(), broken])
    assert "Found 2 QR code(s) (1 broken)" in format_human(result)
    assert "Position (px)" in format_human(result)
    (entry,) = json.loads(format_json([result]))
    assert entry["broken_count"] == 1
    assert entry["unit"] == "px"
    assert [c["status"] for c in entry["qr_codes"]] == ["decoded", "broken"]


def test_empty_result():
    assert format_human(ScanResult("x.pdf", "pt")) == "No QR code found in x.pdf"
