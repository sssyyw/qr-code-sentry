# qr-code-sentry

Find every QR code in PDFs and images, **including damaged ones that no reader can decode**.

Ordinary QR readers report only the codes they manage to decode, so a print-ready document with a smudged, cropped or covered QR code looks the same as one with no code at all. qr-code-sentry combines a QR detector fine-tuned from [RF-DETR](https://github.com/roboflow/rf-detr) with the [zxing-cpp](https://github.com/zxing-cpp/zxing-cpp) decoder:

- every readable QR code (QR, Micro QR, rMQR) is decoded, with its position on the page;
- every QR code that cannot be decoded is reported as **broken**, with the reason;
- other 2D symbols (Data Matrix, Aztec, ...) and barcodes are not reported.

The repository has both halves: the inference tool and the full training pipeline that produced its model.

## Install

Python 3.10 or newer:

```bash
pip install qr-code-sentry            # or: uv tool install qr-code-sentry
```

To train a model or work on the code, install from a clone instead (see [Development](#development)).

The model weights (127 MB) are downloaded from the [Hugging Face Hub](https://huggingface.co/sssyyw/qr-code-sentry) on first use, which takes a few minutes once. They run on CUDA, Apple silicon (MPS) or the CPU. To download them ahead of time, for a container image, CI or a machine that will scan offline, run `qr-code-sentry download-model`; it prints the path of the cached weights.

## Use

```console
$ qr-code-sentry scan examples/sample.pdf
Found 4 QR code(s) (1 broken) in examples/sample.pdf

Page 1, QR #1 (QRCode, EC level M)
  Position (pt): [36.24, 216.24, 180.0, 360.0]
  Text: https://example.com/qr-code-sentry

Page 2, QR #1 (BROKEN, detection confidence 0.982)
  Position (pt): [33.51, 214.62, 180.95, 362.41]
  Error: format information unreadable (format error)
...
```

```bash
qr-code-sentry scan invoice.pdf --json                     # machine-readable results
qr-code-sentry scan invoice.pdf --out-dir out --annotate   # crops, outlined pages, out/invoice.md
qr-code-sentry scan photo.jpg scan.tiff --pages 1,3-5      # images and multi-page TIFFs work too
```

Positions are `[x0, y0, x1, y1]` from the top-left of the page, in PDF points for PDFs and in pixels for images.

| Exit code | Meaning |
|---|---|
| 0 | QR codes were found and all of them were decoded |
| 1 | no QR code was found |
| 2 | error (unreadable file, bad arguments, missing weights, ...) |
| 3 | at least one broken QR code was found |

That makes it easy to gate a print or publishing pipeline: `qr-code-sentry scan proof.pdf || handle_failure`.

Options worth knowing: `--dpi` (PDF render resolution, default 300), `--threshold` (minimum detector confidence for reporting a broken code, default 0.3), `--password` for encrypted PDFs, and `--weights` or `$QR_CODE_SENTRY_WEIGHTS` to use your own model.

### Python

```python
from qr_code_sentry import QRDetector, scan

detector = QRDetector()  # load once, reuse for many files
result = scan("invoice.pdf", detector, pages="1-3")
for qr in result.qr_codes:
    print(qr.page, qr.status, qr.text or qr.error, qr.bbox)
```

## How it works

1. Each PDF page is rendered with PDFium, so vector-drawn and embedded-image codes are both covered. Images are read as they are, one page per frame.
2. zxing-cpp decodes what it can on the full page.
3. The RF-DETR detector scans the full page plus overlapping tiles, so small codes on large pages are found too. Each view is downscaled with area averaging before it reaches the model, because RF-DETR's own resize does not antialias and fine module patterns would otherwise alias away.
4. Every detection that zxing-cpp did not decode is retried on its own, then at twice the resolution.
5. A detection that still does not decode is reported as broken only if it shows at least one QR finder pattern (the corner "eyes"). This keeps other 2D symbols out of the results. The trade-off is that a QR code with all three finder patterns destroyed is not reported.

## Accuracy

On 435 held-out real photos (Roboflow test splits, half of the BoofCV QR benchmark, and barcode-only negatives), at the default threshold of 0.3:

| | Precision | Recall | False positives per image |
|---|---:|---:|---:|
| All real photos | 0.998 | 0.967 | 0.005 |
| BoofCV benchmark (glare, blur, curved, damaged, ...) | 0.997 | 0.973 | 0.008 |
| Barcode-only photos | - | - | 0.000 |

COCO mAP50 is 0.975 and mAP50:95 is 0.788. Printed documents are much easier than these photos. See [MODEL_CARD.md](https://github.com/sssyyw/qr-code-sentry/blob/main/MODEL_CARD.md) for details and limitations.

## Training your own model

From a clone of the repository:

```bash
uv sync --extra train
uv run qr-code-sentry download-data    # needs Kaggle and Roboflow API credentials
uv run qr-code-sentry synth            # 23k synthetic images
uv run qr-code-sentry build-dataset    # synthetic + real photos, real-only test split
uv run qr-code-sentry train --model small
uv run qr-code-sentry evaluate --weights train/small/checkpoint_best_total.pth --thresholds 0.3,0.5
uv run qr-code-sentry export train/small/checkpoint_best_total.pth train/models/my-model.pth
uv run qr-code-sentry scan doc.pdf --weights train/models/my-model.pth
```

`scripts/` wraps these into one command per recipe: `train_small.sh` reproduces the released model end to end, `train_medium.sh` trains the recommended medium model, and `scan.sh` runs inference. They never overwrite an existing run or model.

Training writes each run (checkpoints and logs) to `train/<run>/` and exported weights to `train/models/`. Both `train/` and `datasets/` are git-ignored.

[docs/TRAINING.md](https://github.com/sssyyw/qr-code-sentry/blob/main/docs/TRAINING.md) walks through the pipeline, and [docs/DATA.md](https://github.com/sssyyw/qr-code-sentry/blob/main/docs/DATA.md) lists every data source with its license.

## Development

```bash
git clone https://github.com/sssyyw/qr-code-sentry
cd qr-code-sentry
uv sync --extra train
uv run ruff check . && uv run ruff format --check .
QR_CODE_SENTRY_WEIGHTS=path/to/weights.pth uv run pytest
```

Tests that need the model are skipped when the weights are unavailable. `examples/make_sample.py` regenerates `examples/sample.pdf`, the end-to-end test document.

## License

The code is licensed under [Apache-2.0](https://github.com/sssyyw/qr-code-sentry/blob/main/LICENSE). The released model weights are derived from RF-DETR (Apache-2.0) and were trained on third-party data under its own terms. See [NOTICE](https://github.com/sssyyw/qr-code-sentry/blob/main/NOTICE) and [docs/DATA.md](https://github.com/sssyyw/qr-code-sentry/blob/main/docs/DATA.md).
