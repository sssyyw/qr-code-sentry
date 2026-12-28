#!/usr/bin/env bash
# Train RF-DETR Medium with the recipe recommended in datasets/README.md: the same qr_mix dataset as the released
# small model, so the comparison measures model size only, and the same effective batch of 16.
#
#   scripts/train_medium.sh                                   # Apple silicon: batch 4 x 4, about 45 h
#   BATCH_SIZE=8 GRAD_ACCUM=2 scripts/train_medium.sh         # CUDA GPU with 24 GB or more
#   RUN=train/medium-try2 scripts/train_medium.sh
#
# Compare the evaluation output with the small model before adopting it (see datasets/README.md).
# Never overwrites an existing run or model: pick a new RUN name instead.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${RUN:-train/medium-$(date +%Y%m%d)}
BATCH_SIZE=${BATCH_SIZE:-4}
GRAD_ACCUM=${GRAD_ACCUM:-4}
MODEL_OUT=train/models/$(basename "$RUN").pth
if [[ -e $RUN || -e $RUN.log || -e $MODEL_OUT ]]; then
  echo "error: $RUN, $RUN.log or $MODEL_OUT already exists; set RUN to a new name" >&2
  exit 2
fi
if [[ ! -f datasets/qr_mix/train/_annotations.coco.json ]]; then
  echo "error: datasets/qr_mix is missing; build it first (scripts/train_small.sh shows how)" >&2
  exit 2
fi

uv sync --extra train
mkdir -p "$(dirname "$RUN")" "$(dirname "$MODEL_OUT")"   # train/ is git-ignored and may not exist yet
uv run qr-code-sentry train --model medium --epochs 20 --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --lr 1e-4 \
  --out "$RUN" 2>&1 | tee "$RUN.log"
uv run qr-code-sentry evaluate --weights "$RUN/checkpoint_best_total.pth" --thresholds 0.2,0.3,0.5,0.7
uv run qr-code-sentry export "$RUN/checkpoint_best_total.pth" "$MODEL_OUT"
scripts/sanity_test.sh "$MODEL_OUT"
