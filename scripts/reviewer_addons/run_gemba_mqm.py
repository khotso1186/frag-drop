#!/usr/bin/env python3
"""Thin wrapper around MicrosoftTranslator/GEMBA's official CLI.

GEMBA is intentionally kept external because it is an LLM/API-based metric and
its implementation/model endpoint can change. This wrapper prepares source and
hypothesis files from LADBC inputs and executes the installed official package.
"""
from __future__ import annotations

import argparse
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
    p.add_argument("--source_lang_name", required=True, help="e.g. Indonesian")
    p.add_argument("--target_lang_name", required=True, help="e.g. English")
    p.add_argument("--method", default="GEMBA-MQM", choices=["GEMBA-MQM", "GEMBA-DA"])
    p.add_argument("--model", default="gpt-4",
                   help="Model name understood by the installed official GEMBA package.")
    p.add_argument("--gemba_repo", default="",
                   help="Optional path to MicrosoftTranslator/GEMBA clone; prepended to PYTHONPATH.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_AZURE_KEY")):
        raise SystemExit(
            "GEMBA requires the API credentials expected by the official package: "
            "OPENAI_API_KEY or OPENAI_AZURE_KEY/OPENAI_AZURE_ENDPOINT."
        )

    df = pd.read_csv(args.test_file, sep="\t")
    if "input" not in df.columns:
        raise ValueError(f"{args.test_file} must contain an 'input' column")
    df = df.dropna(subset=["input"]).reset_index(drop=True)
    hyps = Path(args.hyp_file).read_text(encoding="utf-8").splitlines()
    if len(hyps) != len(df):
        raise ValueError(f"Length mismatch: {len(hyps)} hypotheses vs {len(df)} examples")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_file = out_dir / "gemba_source.txt"
    hyp_file = out_dir / "gemba_hypothesis.txt"
    log_file = out_dir / "gemba_stdout.txt"
    src_file.write_text("\n".join(df["input"].astype(str)) + "\n", encoding="utf-8")
    hyp_file.write_text("\n".join(hyps) + "\n", encoding="utf-8")

    cmd = [
        sys.executable, "-m", "gemba",
        f"--source={src_file}",
        f"--hypothesis={hyp_file}",
        f"--source_lang={args.source_lang_name}",
        f"--target_lang={args.target_lang_name}",
        f"--method={args.method}",
        f"--model={args.model}",
    ]
    env = os.environ.copy()
    if args.gemba_repo:
        env["PYTHONPATH"] = str(Path(args.gemba_repo).resolve()) + os.pathsep + env.get("PYTHONPATH", "")

    print("Running official GEMBA package:")
    print(" ".join(cmd))
    proc = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    print(proc.stdout)
    log_file.write_text(proc.stdout, encoding="utf-8")
    print(f"Saved official GEMBA output: {log_file}")


if __name__ == "__main__":
    main()
