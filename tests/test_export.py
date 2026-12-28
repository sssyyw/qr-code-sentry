from qr_code_sentry.training.export import scrub_paths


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
