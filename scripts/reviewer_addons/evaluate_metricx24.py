#!/usr/bin/env python3
"""Run the official Google MetricX-24 predictor on existing LADBC outputs.

The script does not reimplement MetricX. It creates the official JSONL input,
runs google-research/metricx's metricx24.predict module, and summarizes its
predictions. MetricX predicts an error score in [0,25], so LOWER is better.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--test_file", required=True)
    p.add_argument("--hyp_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--metricx_repo", required=True,
                   help="Path to a clone of https://github.com/google-research/metricx")
    p.add_argument("--model", default="google/metricx-24-hybrid-xl-v2p6")
    p.add_argument("--tokenizer", default="google/mt5-xl")
    p.add_argument("--max_input_length", type=int, default=1536)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--qe", action="store_true",
                   help="Run reference-free MetricX-24; reference is replaced with empty string.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo = Path(args.metricx_repo).resolve()
    if not (repo / "metricx24" / "predict.py").exists():
        raise SystemExit(
            f"MetricX repository not found at {repo}. Expected metricx24/predict.py"
        )

    df = pd.read_csv(args.test_file, sep="\t")
    if "input" not in df.columns or "target" not in df.columns:
        raise ValueError(f"{args.test_file} must contain 'input' and 'target' columns")
    df = df.dropna(subset=["input", "target"]).reset_index(drop=True)
    hyps = Path(args.hyp_file).read_text(encoding="utf-8").splitlines()
    if len(hyps) != len(df):
        raise ValueError(f"Length mismatch: {len(hyps)} hypotheses vs {len(df)} examples")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_jsonl = out_dir / "metricx24_input.jsonl"
    output_jsonl = out_dir / "metricx24_output.jsonl"
    summary_json = out_dir / "metricx24_summary.json"

    with input_jsonl.open("w", encoding="utf-8") as f:
        for src, hyp, ref in zip(df["input"], hyps, df["target"]):
            row = {
                "source": str(src),
                "hypothesis": str(hyp),
                "reference": "" if args.qe else str(ref),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    cmd = [
        sys.executable, "-m", "metricx24.predict",
        "--tokenizer", args.tokenizer,
        "--model_name_or_path", args.model,
        "--max_input_length", str(args.max_input_length),
        "--batch_size", str(args.batch_size),
        "--input_file", str(input_jsonl),
        "--output_file", str(output_jsonl),
    ]
    if args.qe:
        cmd.append("--qe")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    print("Running official MetricX-24 predictor:")
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=str(repo), env=env, check=True)

    preds = []
    with output_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                preds.append(float(row["prediction"]))
    if len(preds) != len(df):
        raise RuntimeError(f"MetricX returned {len(preds)} predictions for {len(df)} segments")

    mean_score = sum(preds) / len(preds)
    payload = {
        "metric": "MetricX-24",
        "model": args.model,
        "mode": "QE" if args.qe else "reference-based",
        "higher_is_better": False,
        "score_range": [0, 25],
        "n_segments": len(preds),
        "mean_score": mean_score,
        "segment_scores": preds,
        "test_file": args.test_file,
        "hyp_file": args.hyp_file,
        "official_output_file": str(output_jsonl),
    }
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"MetricX-24 mean error score (lower is better): {mean_score:.6f}")
    print(f"Saved: {summary_json}")


if __name__ == "__main__":
    main()
