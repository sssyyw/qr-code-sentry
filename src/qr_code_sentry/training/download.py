"""Download the public datasets the detector is trained and evaluated on into datasets/raw-data/.

Each source keeps its own license; check docs/DATA.md before redistributing anything derived from it.
Kaggle sources need Kaggle API credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY), and
Roboflow sources need a free Roboflow API key in ROBOFLOW_API_KEY.

    qr-code-sentry download-data                 # everything
    qr-code-sentry download-data --only coco,boofcv
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import RAW_DATA


@dataclass(frozen=True)
class Source:
    name: str
    dest: str  # directory under the raw data directory that the pipeline reads
    role: str
    fetch: Callable[[Path], None]


def download_zip(url: str, dest: Path, member_prefix: str = "") -> None:
    """Download a zip and extract the members under `member_prefix` into `dest`."""
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "download.zip"
        print(f"  downloading {url.split('?')[0]}")
        with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as f:
            shutil.copyfileobj(response, f)
        extract_zip(archive, dest, member_prefix)


def extract_zip(archive: Path, dest: Path, member_prefix: str = "") -> None:
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith(member_prefix):
                continue
            target = (dest / info.filename[len(member_prefix) :]).resolve()
            if not target.is_relative_to(root):  # zip-slip guard
                raise ValueError(f"unsafe path in archive: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def kaggle(slug: str, subdir: str = "") -> Callable[[Path], None]:
    def fetch(dest: Path) -> None:
        import kagglehub

        path = Path(kagglehub.dataset_download(slug)) / subdir
        shutil.copytree(path, dest, dirs_exist_ok=True)

    return fetch


def roboflow(workspace: str, project: str, version: int) -> Callable[[Path], None]:
    def fetch(dest: Path) -> None:
        key = os.environ.get("ROBOFLOW_API_KEY")
        if not key:
            raise RuntimeError("set ROBOFLOW_API_KEY (free at https://app.roboflow.com/settings/api)")
        url = f"https://api.roboflow.com/{workspace}/{project}/{version}/coco?api_key={key}"
        with urllib.request.urlopen(url, timeout=120) as response:
            export = json.load(response)["export"]["link"]
        download_zip(export, dest)

    return fetch


def huggingface(repo_id: str) -> Callable[[Path], None]:
    def fetch(dest: Path) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id, repo_type="dataset", local_dir=dest)

    return fetch


SOURCES = [
    Source(
        "coco",
        "coco",
        "background photos for synthetic images",
        lambda d: download_zip("http://images.cocodataset.org/zips/val2017.zip", d),
    ),
    Source("coledie", "qr_dataset", "clean QR images for synthetic images", kaggle("coledie/qr-codes", "qr_dataset")),
    Source(
        "benign-malicious",
        "QR codes",
        "clean QR images for synthetic images",
        kaggle("samahsadiq/benign-and-malicious-qr-codes", "QR codes"),
    ),
    Source("rf1", "rf1", "real photos with boxes", roboflow("qr-codes", "qr-code-detection-fbvoa", 1)),
    Source("rf2", "rf2", "real photos with boxes", roboflow("roboflow-qsmu6", "qr-codes-detection", 2)),
    Source("boofcv", "boofcv", "real-photo benchmark (valid/test only)", huggingface("devmandan/boofcv-qr-images-v2")),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qr-code-sentry download-data", description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path(RAW_DATA))
    ap.add_argument("--only", help=f"comma-separated subset of: {', '.join(s.name for s in SOURCES)}")
    ap.add_argument("--force", action="store_true", help="download again even if the directory exists")
    a = ap.parse_args(argv)

    wanted = set(a.only.split(",")) if a.only else {s.name for s in SOURCES}
    unknown = wanted - {s.name for s in SOURCES}
    if unknown:
        ap.error(f"unknown source(s): {', '.join(sorted(unknown))}")
    failed = []
    for source in SOURCES:
        if source.name not in wanted:
            continue
        dest = a.data / source.dest
        if dest.exists() and any(dest.iterdir()) and not a.force:
            print(f"{source.name}: {dest} exists, skipping")
            continue
        print(f"{source.name} -> {dest} ({source.role})")
        try:
            source.fetch(dest)
        except Exception as e:  # noqa: BLE001 - report every source that failed, then exit non-zero
            print(f"  failed: {e}", file=sys.stderr)
            failed.append(source.name)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
