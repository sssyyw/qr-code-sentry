# Training

The released model is RF-DETR Small fine-tuned for one class, `qr_code`. One box covers a QR symbol from the outer edges of its finder patterns, without the quiet zone, matching how the BoofCV benchmark is annotated. Readable and damaged codes are the same class: the detector's job is to find QR codes, and zxing-cpp decides whether they decode.

All commands run from the repository root. Downloads go to `datasets/raw-data/`, generated datasets to `datasets/`, training runs (checkpoints, logs) to `train/<run>/`, and exported model weights to `train/models/`. Both `datasets/` and `train/` are git-ignored.

```bash
uv sync --extra train
```

`scripts/train_small.sh` runs every step below with the released model's settings, and `scripts/train_medium.sh` trains the recommended medium model on the same data. Both skip steps whose output already exists and refuse to overwrite an existing run.

## 1. Download the data

```bash
uv run qr-code-sentry download-data
```

See [DATA.md](DATA.md) for the sources, their licenses and the credentials needed.

## 2. Generate synthetic images

```bash
uv run qr-code-sentry synth --train 20000 --valid 1500 --test 1500
```

This writes `datasets/qr_synth` in Roboflow COCO layout. Clean QR symbols (the two Kaggle sets plus 20,000 freshly generated with segno) are warped with random rotation and perspective, then tinted, lit, glared and occasionally inverted, and composited onto COCO photos. Images get motion blur, defocus, low-resolution resampling, noise and JPEG compression. Non-QR barcodes (Data Matrix, Aztec, PDF417, Code 128, EAN-13, ...) are pasted as unlabeled distractors, which teaches the model to ignore them. About 8% of images have no QR code at all.

Sources are split by identity (payload or background file), so no QR symbol or background photo appears in more than one split. Generation is deterministic for a given `--seed`.

## 3. Assemble the training set

```bash
uv run qr-code-sentry build-dataset
```

This writes `datasets/qr_mix`:

| Split | Contents |
|---|---|
| train | synthetic train + Roboflow train photos (oversampled 4x) + barcode-only negatives |
| valid | synthetic valid + Roboflow valid photos + half of BoofCV |
| test | real photos only: Roboflow test + the other half of BoofCV + barcode-only negatives |

Roboflow train photos that near-duplicate (by perceptual hash, including flips) any valid or test photo are dropped, because Roboflow exports often contain augmented copies of the same shot. Images are symlinked with relative links, not copied, so `datasets/` can be moved as a whole.

## 4. Train

```bash
uv run qr-code-sentry train --model small            # the released model: 20 epochs, about 10 h on an M-series Mac
uv run qr-code-sentry train --model small --pilot    # 1,600-image subset, to time an epoch first
```

Defaults match the released run: batch size 8 with 2 gradient accumulation steps (effective batch 16), learning rate 1e-4 (1.5e-4 for the encoder), 1 warmup epoch, EMA weights, early stopping. `--model` also takes `nano`, `medium` and `large`. Training uses CUDA, then MPS, then the CPU. On macOS the MPS allocator is capped at 70% of the recommended maximum, so a run that outgrows memory fails fast instead of stalling in swap. Resume with `--resume train/small/last.ckpt`.

## 5. Evaluate

```bash
uv run qr-code-sentry evaluate --weights train/small/checkpoint_best_total.pth --thresholds 0.2,0.3,0.5,0.7
```

This reports COCO mAP plus precision, recall and false positives per image at each threshold, overall and per data source. Images go through the same preprocessing as `scan`.

## 6. Export and use

```bash
uv run qr-code-sentry export train/small/checkpoint_best_total.pth train/models/qr-code-sentry-small.pth
uv run qr-code-sentry scan doc.pdf --weights train/models/qr-code-sentry-small.pth
```

`export` keeps only the weights and model config, and checks that the result loads with `torch.load(weights_only=True)`, so users never unpickle arbitrary objects.
