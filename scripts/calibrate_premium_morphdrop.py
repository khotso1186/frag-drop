#!/usr/bin/env python3
"""Calibrate Premium-Calibrated MORPH-DROP masks.

This is the low-hyperparameter MORPH-DROP policy proposed in the paper draft.
It consumes the v6/v7 analysis layer_curves.tsv containing RC/AE curves and
fragmentation/premium columns, then writes a JSON file with one mask per
language. The only compute knob is --target_keep_frac, shared with all baselines.

Example:
  PYTHONPATH=src python scripts/calibrate_premium_morphdrop.py \
    --layer_curves mda_multimodel_v6_effective/layer_curves.tsv \
    --output premium_morphdrop_masks.json \
    --target_keep_frac 0.80
"""
from __future__ import annotations

import argparse
import json

from ladbc.training.morphdrop import calibrate_premium_masks_from_layer_curves


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--layer_curves", required=True, help="layer_curves.tsv from the effective-fragmentation analysis script")
    ap.add_argument("--output", default="premium_morphdrop_masks.json")
    ap.add_argument("--target_keep_frac", type=float, default=0.80,
                    help="Average retained layer fraction kappa. Same budget used by baselines.")
    ap.add_argument("--protect_first_n", type=int, default=2)
    ap.add_argument("--protect_last_n", type=int, default=1)
    ap.add_argument("--candidate_start_frac", type=float, default=0.50,
                    help="Only layers from ceil(L*candidate_start_frac) to L-1 are candidates; final layer is protected.")
    args = ap.parse_args()

    payload = calibrate_premium_masks_from_layer_curves(
        layer_curves_tsv=args.layer_curves,
        output_json=args.output,
        target_keep_frac=args.target_keep_frac,
        protect_first_n=args.protect_first_n,
        protect_last_n=args.protect_last_n,
        candidate_start_frac=args.candidate_start_frac,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
