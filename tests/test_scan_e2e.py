"""End-to-end: the CLI and the Python API on the generated sample document, with the real detector."""

import json
import os
import subprocess
import sys

import pytest
from make_sample import INVERTED_TEXT, READABLE_TEXT, SMALL_TEXT
from pdf_to_png import first_page_png

from qr_code_sentry import BROKEN, DECODED, scan
from qr_code_sentry.detector import WEIGHTS_ENV

pytestmark = pytest.mark.model


def test_scan_sample_pdf(sample_pdf, detector, tmp_path):
    result = scan(sample_pdf, detector, out_dir=tmp_path, annotate=True)
    found = [(qr.page, qr.status, qr.text) for qr in result.qr_codes]
    assert found == [
        (1, DECODED, READABLE_TEXT),
        (2, BROKEN, ""),
        (3, DECODED, SMALL_TEXT),
        (3, DECODED, INVERTED_TEXT),
    ]
    assert result.unit == "pt"
    broken = result.qr_codes[1]
    assert broken.confidence is not None and broken.confidence > 0.5
    assert broken.error
    # Page 1's code sits at (0.5 in, 3 in), 2 in wide: (36, 216, 180, 360) pt.
    assert result.qr_codes[0].bbox == pytest.approx([36, 216, 180, 360], abs=3)
    assert all(qr.image_path and os.path.isfile(qr.image_path) for qr in result.qr_codes)
    assert len(result.annotated_pages) == 5


def test_cli_exit_codes_and_json(sample_pdf, detector, tmp_path):
    env = {**os.environ}

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "qr_code_sentry", "scan", *map(str, args)], capture_output=True, text=True, env=env
        )

    broken = run(sample_pdf, "--pages", "2", "--json")
    assert broken.returncode == 3, broken.stderr
    if not os.environ.get(WEIGHTS_ENV):  # the released model loads and runs without warnings
        assert broken.stderr == ""
    (entry,) = json.loads(broken.stdout)
    assert entry["broken_count"] == 1

    ok = run(sample_pdf, "--pages", "1,3", "--out-dir", tmp_path)
    assert ok.returncode == 0, ok.stderr
    assert (tmp_path / "sample.md").is_file()

    assert run(sample_pdf, "--pages", "4-5").returncode == 1  # Data Matrix and text only

    png = first_page_png(sample_pdf, tmp_path / "page1.png")
    image = run(png, "--json")
    assert image.returncode == 0, image.stderr
    (entry,) = json.loads(image.stdout)
    assert entry["unit"] == "px"
    assert [c["text"] for c in entry["qr_codes"]] == [READABLE_TEXT]
