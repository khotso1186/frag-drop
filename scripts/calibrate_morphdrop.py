#!/usr/bin/env python
"""
Calibrate MORPH-DROP masks from measure_stabilisation_depth_v4 layer_curves.tsv.

Example:
  PYTHONPATH=src python scripts/calibrate_morphdrop.py \
      --layer_curves mda_validation/layer_curves.tsv \
      --output morphdrop_masks.json \
      --keep_frac_low 0.58 --keep_frac_mid 0.67 --keep_frac_high 0.83 --keep_frac_vhigh 1.0
"""
from __future__ import annotations

import argparse
import json
from ladbc.training.morphdrop import calibrate_masks_from_layer_curves


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--layer_curves", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--keep_frac_low", type=float, default=0.58)
    p.add_argument("--keep_frac_mid", type=float, default=0.67)
    p.add_argument("--keep_frac_high", type=float, default=0.83)
    p.add_argument("--keep_frac_vhigh", type=float, default=1.0)
    p.add_argument("--alpha_rc", type=float, default=0.5)
    p.add_argument("--beta_ae", type=float, default=0.4)
    p.add_argument("--gamma_ci", type=float, default=0.1)
    p.add_argument("--protect_first_n", type=int, default=2)
    p.add_argument("--protect_last_n", type=int, default=1)
    p.add_argument("--candidate_start_frac", type=float, default=0.45)
    args = p.parse_args()
    payload = calibrate_masks_from_layer_curves(
        layer_curves_tsv=args.layer_curves,
        output_json=args.output,
        keep_frac_by_band={
            "low": args.keep_frac_low,
            "mid": args.keep_frac_mid,
            "high": args.keep_frac_high,
            "vhigh": args.keep_frac_vhigh,
        },
        alpha_rc=args.alpha_rc,
        beta_ae=args.beta_ae,
        gamma_ci=args.gamma_ci,
        protect_first_n=args.protect_first_n,
        protect_last_n=args.protect_last_n,
        candidate_start_frac=args.candidate_start_frac,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
