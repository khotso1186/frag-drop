#!/usr/bin/env python3
"""
scripts/plot_zero_shot_efficiency.py
====================================

Plot quality-efficiency tradeoffs from zero-shot inference evaluation folders
created by evaluate_causal_mt_zero_shot.py or evaluate_hf_seq2seq_zero_shot.py.

Example:
PYTHONPATH=src python scripts/plot_zero_shot_efficiency.py \
  --eval_dir eval_zero_shot_decoder_only/tur_en/flores200/ctx1 \
  --output_dir eval_zero_shot_decoder_only/tur_en/flores200/ctx1/plots \
  --metric chrf \
  --reference_strategy full_depth
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--output_dir", default="")
    p.add_argument("--metric", choices=["chrf", "bleu"], default="chrf")
    p.add_argument("--reference_strategy", default="full_depth")
    return p.parse_args()


def load_records(eval_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(eval_dir.glob("*_scores.json")):
        with open(p, "r", encoding="utf-8") as f:
            r = json.load(f)
        flat = {k: v for k, v in r.items() if isinstance(v, (str, int, float, bool)) or v is None}
        eff = r.get("efficiency", {})
        if isinstance(eff, dict):
            for k, v in eff.items():
                if isinstance(v, (str, int, float, bool)) or v is None:
                    flat.setdefault(k, v)
        rows.append(flat)
    if not rows:
        raise SystemExit(f"No *_scores.json files found in {eval_dir}")
    return pd.DataFrame(rows)


def save_bar(df, x, y, out, ylabel):
    plt.figure(figsize=(7.0, 3.8))
    plt.bar(df[x].astype(str), df[y].astype(float))
    plt.ylabel(ylabel)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(out.with_suffix(".png"), dpi=300)
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()


def save_scatter(df, x, y, out, xlabel, ylabel):
    plt.figure(figsize=(5.2, 4.2))
    plt.scatter(df[x].astype(float), df[y].astype(float), s=70)
    for _, r in df.iterrows():
        plt.annotate(str(r["strategy"]), (float(r[x]), float(r[y])), xytext=(4, 4), textcoords="offset points", fontsize=8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out.with_suffix(".png"), dpi=300)
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()


def main():
    args = parse_args()
    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.output_dir) if args.output_dir else eval_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_records(eval_dir)
    df.to_csv(out_dir / "zero_shot_efficiency_summary.csv", index=False)

    metric = args.metric
    if "strategy" not in df.columns:
        raise SystemExit("Missing strategy column.")

    # Sort with reference first.
    df["_rank"] = df["strategy"].apply(lambda x: 0 if x == args.reference_strategy else 1)
    df = df.sort_values(["_rank", "strategy"]).drop(columns=["_rank"])

    for col, label in [
        ("overall_examples_per_second", "Overall examples/s"),
        ("overall_total_tokens_per_second", "Overall tokens/s"),
        ("actual_inference_time_sec", "Inference time (s)"),
        ("mean_active_decoder_layers", "Active decoder layers"),
        ("mean_active_encoder_layers", "Active encoder layers"),
        ("peak_gpu_allocated_mb", "Peak GPU allocated (MB)"),
        ("mean_generated_tokens_per_example", "Generated tokens/example"),
    ]:
        if col in df.columns:
            save_bar(df, "strategy", col, out_dir / col, label)

    if metric in df.columns and "overall_examples_per_second" in df.columns:
        save_scatter(
            df, "overall_examples_per_second", metric,
            out_dir / f"{metric}_vs_examples_per_second",
            "Overall examples/s", metric.upper()
        )
    if metric in df.columns and "estimated_overall_flops_saved_frac" in df.columns:
        tmp = df.copy()
        tmp["flops_saved_percent"] = 100.0 * tmp["estimated_overall_flops_saved_frac"].astype(float)
        save_scatter(
            tmp, "flops_saved_percent", metric,
            out_dir / f"{metric}_vs_flops_saved",
            "Estimated FLOPs saved (%)", metric.upper()
        )

    print(f"Saved plots and summary to {out_dir}")


if __name__ == "__main__":
    main()
