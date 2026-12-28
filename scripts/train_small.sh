#!/usr/bin/env bash
# Reproduce the released RF-DETR Small model (v0.1.0) end to end: data, training, evaluation, export, sanity test.
#
#   scripts/train_small.sh                    # new run in train/small-<date>
#   RUN=train/small-try2 scripts/train_small.sh
#
# Existing downloads and generated datasets are reused, so only missing steps run. About 10 h on an M-series Mac.
# Never overwrites an existing run or model: pick a new RUN name instead.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${RUN:-train/small-$(date +%Y%m%d)}
MODEL_OUT=train/models/$(basename "$RUN").pth
if [[ -e $RUN || -e $RUN.log || -e $MODEL_OUT ]]; then
  echo "error: $RUN, $RUN.log or $MODEL_OUT already exists; set RUN to a new name" >&2
  exit 2
fi

uv sync --extra train
mkdir -p "$(dirname "$RUN")" "$(dirname "$MODEL_OUT")"   # train/ is git-ignored and may not exist yet
uv run qr-code-sentry download-data   # skips sources that are already in datasets/raw-data
if [[ ! -f datasets/qr_synth/train/_annotations.coco.json ]]; then
  uv run qr-code-sentry synth --train 20000 --valid 1500 --test 1500 --per-class 15000 --segno 20000 --seed 0
fi
if [[ ! -f datasets/qr_mix/train/_annotations.coco.json ]]; then
  uv run qr-code-sentry build-dataset --real-repeat 4
fi

uv run qr-code-sentry train --model small --epochs 20 --batch-size 8 --grad-accum 2 --lr 1e-4 --out "$RUN" 2>&1 | tee "$RUN.log"
uv run qr-code-sentry evaluate --weights "$RUN/checkpoint_best_total.pth" --thresholds 0.2,0.3,0.5,0.7
uv run qr-code-sentry export "$RUN/checkpoint_best_total.pth" "$MODEL_OUT"
scripts/sanity_test.sh "$MODEL_OUT"
