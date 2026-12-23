#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/content/drive/MyDrive/ladbc}"
INPUT="${INPUT:-${PROJECT_DIR}/results/frag_transfer_validation/cross_language_mask_transfer.tsv}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/results/frag_transfer_validation}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
mkdir -p "${OUTPUT_DIR}" "${PROJECT_DIR}/images/illustrative"

python "${PROJECT_DIR}/scripts/plot_fragmentation_transfer_defense.py" \
  --input "${INPUT}" \
  --output_dir "${OUTPUT_DIR}" \
  --score_col chrf \
  --metric_name 'ChrF++' \
  --bootstrap_repeats 4000 \
  --random_repeats 2000 \
  --seed 42

cp "${OUTPUT_DIR}/fragmentation_transfer_defensive_validation.pdf" \
   "${PROJECT_DIR}/images/illustrative/fragmentation_transfer_defensive_validation.pdf"
cp "${OUTPUT_DIR}/fragmentation_transfer_defensive_validation.png" \
   "${PROJECT_DIR}/images/illustrative/fragmentation_transfer_defensive_validation.png"
