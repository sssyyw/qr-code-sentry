#!/usr/bin/env bash
# Find and decode QR codes, including broken ones, in PDFs and images. All arguments go to `qr-code-sentry scan`.
#
#   scripts/scan.sh doc.pdf
#   scripts/scan.sh doc.pdf photo.jpg --out-dir out --annotate
#   scripts/scan.sh doc.pdf --weights train/models/my-model.pth
#
# Without --weights (or $QR_CODE_SENTRY_WEIGHTS) the released model is downloaded from Hugging Face.
# Exit codes: 0 all decoded, 1 none found, 2 error, 3 broken codes found.
set -euo pipefail
exec uv run --project "$(dirname "$0")/.." qr-code-sentry scan "$@"
