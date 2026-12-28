---
license: apache-2.0
library_name: rfdetr
pipeline_tag: object-detection
base_model: roboflow/rf-detr-small
tags:
  - qr-code
  - object-detection
  - rf-detr
  - document-processing
---

# qr-code-sentry RF-DETR Small

A one-class (`qr_code`) object detector fine-tuned from [RF-DETR Small](https://github.com/roboflow/rf-detr). It finds QR codes, readable or damaged, in documents and photos. It is the detector behind [qr-code-sentry](https://github.com/sssyyw/qr-code-sentry), which pairs it with the zxing-cpp decoder to report every QR code in a file and flag the ones that cannot be decoded.

## Use

```bash
pip install qr-code-sentry
qr-code-sentry scan document.pdf
```

To use the weights directly:

```python
import rfdetr
from huggingface_hub import hf_hub_download

model = rfdetr.from_checkpoint(hf_hub_download("sssyyw/qr-code-sentry", "qr-code-sentry-small.pth", revision="v0.1.0"))
```

When calling `model.predict` yourself, downscale the image to at most 512 px on its long side with area averaging (for example PIL's `Image.Resampling.BOX`) first. RF-DETR trains with antialiased resizing, but `predict` resizes without antialiasing by default. On the test set below, that one step raises recall from 0.87 to 0.97.

## Training

| | |
|---|---|
| Base model | RF-DETR Small, COCO-pretrained (Apache-2.0) |
| Resolution | 512 x 512 |
| Schedule | 20 epochs, effective batch 16, lr 1e-4 (encoder 1.5e-4), 1 warmup epoch, EMA |
| Hardware | Apple M-series GPU (MPS), about 10 hours |
| Train | 22,969 images: 20,000 synthetic, 2,708 real photos (Roboflow, oversampled 4x), 261 barcode-only negatives |
| Valid (checkpoint selection) | 1,995 images: 1,500 synthetic, 271 Roboflow, 224 BoofCV |
| Test | 435 real photos only: 134 Roboflow, 237 BoofCV, 64 barcode-only negatives |

Synthetic images composite clean QR symbols onto COCO photos with random perspective, lighting, glare, color, inversion, blur, noise, JPEG artifacts and occluders, alongside unlabeled non-QR symbols (Data Matrix, Aztec, PDF417, 1D barcodes) as distractors. The full pipeline and every data source are documented in the repository ([TRAINING.md](https://github.com/sssyyw/qr-code-sentry/blob/main/docs/TRAINING.md), [DATA.md](https://github.com/sssyyw/qr-code-sentry/blob/main/docs/DATA.md)).

## Evaluation

Held-out real photos (no near-duplicates of training images), with the preprocessing above:

| Source | Images | Boxes | mAP50:95 | mAP50 |
|---|---:|---:|---:|---:|
| All | 435 | 1,099 | 0.788 | 0.975 |
| Roboflow QR Code Detection v1 | 22 | 15 | 0.869 | 0.900 |
| Roboflow qr codes detection v2 | 112 | 414 | 0.736 | 0.970 |
| BoofCV benchmark | 237 | 670 | 0.812 | 0.980 |

Precision, recall and false positives per image (FP/img) at IoU 0.5, over all 435 images:

| Threshold | Precision | Recall | FP/img |
|---:|---:|---:|---:|
| 0.2 | 0.992 | 0.971 | 0.021 |
| **0.3 (default)** | **0.998** | **0.967** | **0.005** |
| 0.5 | 1.000 | 0.950 | 0.000 |
| 0.7 | 1.000 | 0.907 | 0.000 |

There were no false positives on the 64 barcode-only photos at any of these thresholds.

## Limitations

- The model was trained mostly on photos and synthetic composites. Clean printed documents are easier, but unusual designs (logos over the code, dot-shaped or rounded modules, strong color styling) were rare in training.
- Very small codes (under about 2.5% of the image's short side) are below the training distribution. qr-code-sentry scans tiles of large pages to compensate.
- Micro QR and rMQR codes were not part of training, but zxing-cpp still decodes them when they are readable.
- Half of BoofCV was used for checkpoint selection, so its test half is not fully independent of model selection.

## License

The weights are released under Apache-2.0, as a derivative of RF-DETR (Apache-2.0). The training data comes from third parties under its own terms; see [DATA.md](https://github.com/sssyyw/qr-code-sentry/blob/main/docs/DATA.md).
