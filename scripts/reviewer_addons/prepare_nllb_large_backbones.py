#!/usr/bin/env python3
"""Additive preparation helper for NLLB-200 1.3B and 3.3B zero-shot runs.

It delegates checkpoint handling to the project's existing
prepare_zero_shot_seq2seq_policy_checkpoints.py, so no existing evaluator or
training code is modified.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

MODELS = {
    "nllb-1.3b": "facebook/nllb-200-distilled-1.3B",
    "nllb-3.3b": "facebook/nllb-200-3.3B",
}


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--sizes", nargs="+", choices=sorted(MODELS), default=["nllb-1.3b", "nllb-3.3b"])
    p.add_argument("--raw_root", default="raw_checkpoints")
    p.add_argument("--output_runs", default="runs_zero_shot")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epoch_subdir", default="raw")
    p.add_argument("--policies", nargs="+", default=["full_depth", "angular_block", "deepest_block", "morphdrop_premium"])
    p.add_argument("--copy", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--hf_token", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    scripts_dir = Path(__file__).resolve().parents[1]
    preparer = scripts_dir / "prepare_zero_shot_seq2seq_policy_checkpoints.py"
    if not preparer.exists():
        raise SystemExit(f"Expected existing preparer at: {preparer}")

    models = [MODELS[k] for k in args.sizes]
    cmd = [
        sys.executable, str(preparer),
        "--models", *models,
        "--model_keys", *args.sizes,
        "--raw_root", args.raw_root,
        "--output_runs", args.output_runs,
        "--epoch_subdir", args.epoch_subdir,
        "--seed", str(args.seed),
        "--policies", *args.policies,
    ]
    if args.copy:
        cmd.append("--copy")
    if args.force:
        cmd.append("--force")
    if args.hf_token:
        cmd += ["--hf_token", args.hf_token]

    print("Preparing larger NLLB checkpoints with the existing LADBC preparer:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print("\nIMPORTANT: both requested larger backbones have 24 decoder layers.")
    print("Do not reuse a mask calibrated for the 12-layer NLLB-600M decoder.")
    print("Calibrate a new 24-layer mask bank before FRAG-DROP evaluation.")


if __name__ == "__main__":
    main()
