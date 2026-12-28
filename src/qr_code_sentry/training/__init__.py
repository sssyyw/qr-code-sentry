"""Training pipeline: data download, synthetic data, dataset assembly, RF-DETR fine-tuning, evaluation, export."""

# Default locations, relative to the repository root (all git-ignored).
RAW_DATA = "datasets/raw-data"  # downloaded third-party data
