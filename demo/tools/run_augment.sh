#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"

"${PYTHON_BIN}" demo/tools/augment_half_mask_50.py \
  --input-dir demo/gso/half_mask_50 \
  --output-dir demo/gso/half_mask_50_aug_c1_8_bx-50 \
  --transform-method visible_center \
  --visible-center-frame-divisor 1.8 \
  --visible-center-bias-x -100 \
  --keep-visible \
  --overwrite
