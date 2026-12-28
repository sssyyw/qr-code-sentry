import pytest

from qr_code_sentry.training.export import RELEASE_KEYS, release_checkpoint, scrub_paths


def test_scrub_paths_blanks_local_paths_at_any_depth():
    args = {
        "dataset_dir": "/Users/someone/data/qr_mix",
        "output_dir": "C:\\Users\\someone\\runs",
        "cache": "~/models",
        "nested": {"paths": ["/tmp/a", "relative/b"]},
        "lr_scheduler_monitor": "val/loss",
        "pretrain_weights": "rf-detr-small.pth",
        "class_names": ["qr_code"],
        "lr": 1e-4,
        "resume": None,
    }
    assert scrub_paths(args) == {
        "dataset_dir": "",
        "output_dir": "",
        "cache": "",
        "nested": {"paths": ["", "relative/b"]},
        "lr_scheduler_monitor": "val/loss",
        "pretrain_weights": "rf-detr-small.pth",
        "class_names": ["qr_code"],
        "lr": 1e-4,
        "resume": None,
    }


def test_release_checkpoint_keeps_model_config_without_local_paths():
    ckpt = {
        "model": {"w": 1},
        "args": {"dataset_dir": "/data/qr_mix", "lr": 1e-4},
        "model_name": "RFDETRSmall",
        "model_config": {"resolution": 512, "pretrain_weights": "/home/someone/rf-detr-small.pth"},
        "rfdetr_version": "1.14.1",
        "optimizer_states": [1],
    }
    assert release_checkpoint(ckpt, "ckpt.pth") == {
        "model": {"w": 1},
        "args": {"dataset_dir": "", "lr": 1e-4},
        "model_name": "RFDETRSmall",
        "model_config": {"resolution": 512, "pretrain_weights": ""},
        "rfdetr_version": "1.14.1",
    }


def test_release_checkpoint_requires_model_config():
    ckpt = {k: {} for k in RELEASE_KEYS if k != "model_config"}
    with pytest.raises(ValueError, match="lacks model_config"):
        release_checkpoint(ckpt, "old.pth")
