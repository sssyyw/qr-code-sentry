"""Locating the detector weights, and the download-model command, without touching the network."""

from pathlib import Path

import pytest

from qr_code_sentry import detector
from qr_code_sentry.cli import EXIT_ERROR, EXIT_OK, main


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """Stand-in for the Hugging Face cache; `cached` toggles whether the weights are already there."""
    import huggingface_hub

    weights = tmp_path / detector.WEIGHTS_FILE
    weights.write_bytes(b"weights")
    hub = type("Hub", (), {"cached": False, "fail": None})()

    def try_to_load_from_cache(repo, filename, revision=None):
        return str(weights) if hub.cached else None

    def hf_hub_download(repo, filename, revision=None):
        assert not hub.cached, "cached weights must load without contacting the Hub"
        assert (repo, filename, revision) == (detector.WEIGHTS_REPO, detector.WEIGHTS_FILE, detector.WEIGHTS_REVISION)
        if hub.fail:
            raise hub.fail
        return str(weights)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", try_to_load_from_cache)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.delenv(detector.WEIGHTS_ENV, raising=False)
    hub.path = weights
    return hub


def test_first_download_is_announced_on_stderr(fake_hub, capsys):
    assert detector.download_release_weights() == fake_hub.path
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"Downloading the detector weights ({detector.WEIGHTS_SIZE})" in captured.err


def test_cached_weights_load_silently_and_offline(fake_hub, capsys):
    fake_hub.cached = True
    assert detector.download_release_weights() == fake_hub.path
    assert capsys.readouterr().err == ""


def test_download_model_prints_the_path(fake_hub, capsys):
    fake_hub.cached = True
    assert main(["download-model"]) == EXIT_OK
    assert capsys.readouterr().out == f"{fake_hub.path}\n"


def test_download_model_reports_hub_errors(fake_hub, capsys):
    fake_hub.fail = ConnectionError("no network")
    assert main(["download-model"]) == EXIT_ERROR
    err = capsys.readouterr().err
    assert "could not download the detector weights" in err
    assert "no network" in err


def test_explicit_weights_win_over_the_release(monkeypatch, tmp_path):
    own = tmp_path / "own.pth"
    own.write_bytes(b"weights")
    monkeypatch.setenv(detector.WEIGHTS_ENV, str(own))
    assert detector.explicit_weights() == own
    assert detector.explicit_weights(tmp_path / "own.pth") == own
    with pytest.raises(OSError, match="not found"):
        detector.explicit_weights(Path(tmp_path / "missing.pth"))
    monkeypatch.delenv(detector.WEIGHTS_ENV)
    assert detector.explicit_weights() is None
