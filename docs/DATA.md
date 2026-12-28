# Data sources

None of the data below is redistributed in this repository. `qr-code-sentry download-data` fetches it from the original publishers into `datasets/raw-data/`, and each source keeps its own license. Check those terms yourself before redistributing anything built from them.

| `datasets/raw-data/` directory | Source | Used for | License |
|---|---|---|---|
| `coco/val2017` | [COCO 2017 validation images](https://cocodataset.org/) | backgrounds of synthetic images | annotations CC BY 4.0; images under their individual Flickr licenses ([COCO terms](https://cocodataset.org/#termsofuse)) |
| `qr_dataset` | Kaggle [`coledie/qr-codes`](https://www.kaggle.com/datasets/coledie/qr-codes) | clean QR symbols pasted into synthetic images | see the Kaggle page (**TODO: confirm**) |
| `QR codes` | Kaggle [`samahsadiq/benign-and-malicious-qr-codes`](https://www.kaggle.com/datasets/samahsadiq/benign-and-malicious-qr-codes) | clean QR symbols pasted into synthetic images | see the Kaggle page (**TODO: confirm**) |
| `rf1` | Roboflow Universe [QR Code Detection v1](https://universe.roboflow.com/qr-codes/qr-code-detection-fbvoa) | real photos: train, valid, test | CC BY 4.0 |
| `rf2` | Roboflow Universe [qr codes detection v2](https://universe.roboflow.com/roboflow-qsmu6/qr-codes-detection) | real photos: train, valid, test | CC BY 4.0 |
| `boofcv` | [BoofCV QR benchmark](https://boofcv.org/) by Peter Abeles, via the Hugging Face mirror [`devmandan/boofcv-qr-images-v2`](https://huggingface.co/datasets/devmandan/boofcv-qr-images-v2) | real photos: **valid and test only**, never trained on | no explicit license; published openly as a benchmark |
| `Dataset 3/BarCode` | barcode-only photos (**TODO: source**) | negatives (images without QR codes) in train and test | **TODO** |
| (generated) | [segno](https://github.com/heuer/segno) and zxing-cpp | freshly generated QR symbols and non-QR distractor symbols | generated |

## Credentials

- Kaggle: an API token in `~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` and `KAGGLE_KEY` ([how to get one](https://www.kaggle.com/docs/api)).
- Roboflow: a free API key in `ROBOFLOW_API_KEY` (Roboflow app, Settings, API Keys).
- COCO and BoofCV need no credentials.

`qr-code-sentry download-data --only coco,boofcv` fetches a subset. Directories that already exist are skipped unless `--force` is given.

## Optional sources

The barcode-only negatives are optional: if `datasets/raw-data/Dataset 3/BarCode` is missing, `build-dataset` simply adds no negatives. Any folder of photos that show barcodes but no QR codes can take its place. Images in which zxing-cpp finds a QR code are dropped automatically.
