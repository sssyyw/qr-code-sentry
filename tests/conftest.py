from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from make_sample import make_sample

    path = tmp_path_factory.mktemp("sample") / "sample.pdf"
    make_sample(path)
    return path


@pytest.fixture(scope="session")
def detector():
    """The released detector; skipped when its weights are neither configured nor downloadable."""
    from qr_code_sentry.detector import WEIGHTS_ENV, QRDetector

    try:
        return QRDetector()
    except OSError as e:
        if os.environ.get("CI_REQUIRE_MODEL"):
            raise
        pytest.skip(f"detector weights unavailable (set {WEIGHTS_ENV}): {e}")
