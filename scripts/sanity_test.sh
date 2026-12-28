#!/usr/bin/env bash
# Scan the private sanity-test document named in datasets/sanitytest/expected.json and compare the result with datasets/sanitytest/expected.json.
# Fails if any QR code is missed, added, or decoded differently.
#
#   scripts/sanity_test.sh                              # released weights
#   scripts/sanity_test.sh train/models/my-model.pth    # a candidate model
set -euo pipefail
cd "$(dirname "$0")/.."

DIR=datasets/sanitytest
if [[ ! -f $DIR/expected.json ]]; then
  echo "error: $DIR is a private maintainer test set and is not part of the repository" >&2
  exit 2
fi
PDF=$DIR/$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["file"])' "$DIR/expected.json")
args=("$PDF" --json)
if [[ $# -gt 0 ]]; then
  args+=(--weights "$1")
fi

# Exit code 3 (broken codes found) is the expected outcome for this document.
status=0
result=$(uv run qr-code-sentry scan "${args[@]}") || status=$?
if [[ $status -ne 3 ]]; then
  echo "FAIL: expected exit code 3 (broken codes found), got $status" >&2
  exit 1
fi

RESULT=$result uv run python - "$DIR/expected.json" <<'PY'
import json
import os
import sys

expected = json.load(open(sys.argv[1]))["qr_codes"]
found = [
    {k: qr[k] for k in ("page", "index", "status", "text")}
    for qr in json.loads(os.environ["RESULT"])[0]["qr_codes"]
]
if found == expected:
    broken = sum(qr["status"] == "broken" for qr in found)
    print(f"PASS: {len(found)} QR codes ({broken} broken), as expected")
    sys.exit(0)
key = lambda qr: (qr["page"], qr["index"])
exp, got = {key(q): q for q in expected}, {key(q): q for q in found}
for k in sorted(exp.keys() | got.keys()):
    if exp.get(k) != got.get(k):
        print(f"page {k[0]} #{k[1]}: expected {exp.get(k)}, got {got.get(k)}", file=sys.stderr)
print("FAIL: result differs from expected.json", file=sys.stderr)
sys.exit(1)
PY
